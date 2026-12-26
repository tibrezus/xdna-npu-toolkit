"""Device-independent tests for runner.py and enable.py (#86).

Both modules are mostly subprocess calls into the AMD stack, which cannot be
covered without a device. What can be covered -- and what matters -- is the
decision layer around them: parsing the subprocess output that decides whether
an embed run worked, the VAIP config whose device field selects the target,
the `xrt-smi examine` BDF extraction, and enable.py's root gate.

The os.execvp re-exec in enable._ensure_root would REPLACE the pytest process;
the autouse guard that makes it a failure lives in tests/conftest.py (#102).
"""

import json
import os
import subprocess

import pytest

from xdna_npu import enable, runner


# The execvp guard (_never_exec) now lives in tests/conftest.py, where it
# covers every test module -- see #102.


# ─── runner._parse_embed_run: the contract with the subprocess scripts ──────

def run_out(stdout, stderr="", returncode=0):
    proc = subprocess.CompletedProcess(args=["x"], returncode=returncode,
                                       stdout=stdout, stderr=stderr)
    return runner._parse_embed_run(proc, "the text", device="NPU")


def test_markers_are_parsed_from_stdout_or_stderr():
    """__EMB__/__MS__ are the channel between the embed script and the caller,
    and the parser scans both streams: a script that logs to stderr is still
    understood."""
    ok = run_out("__EMB__ [0.1, 0.2, 0.3]\n__MS__ 12.5")
    assert ok.dim == 3 and ok.ms == 12.5 and not ok.error, ok
    assert ok.embedding == [0.1, 0.2, 0.3] and ok.device == "NPU"

    to_stderr = run_out("", "__EMB__ [1.0, 2.0]\n__MS__ 0.25")
    assert to_stderr.dim == 2 and to_stderr.ms == 0.25 and not to_stderr.error, to_stderr


def test_malformed_marker_is_diagnosed_not_raised():
    """A non-numeric __MS__ or non-JSON __EMB__ must not crash the caller --
    and must not masquerade as a successful run either: an unusable payload is
    a diagnosed error (review of #110). The old contract degraded quietly to
    dim 0 with error="", which the CLI then reported as a clean dim-0 success
    -- the #95 silent-corruption defect through a second door."""
    bad = run_out("__EMB__ not-json\n__MS__ not-a-float")
    assert bad.dim == 0 and bad.ms == 0.0, bad
    assert "__EMB__" in bad.error and "__MS__" in bad.error, bad.error


def test_nonzero_exit_without_a_marker_becomes_an_error():
    """Returncode != 0 with no marker: the output tail becomes the error, so a
    segfault or an ImportError is surfaced instead of an empty embedding that
    looks like a successful run."""
    crash = run_out("Traceback...\nImportError: no onnxruntime", returncode=1)
    assert crash.error and "exit 1" in crash.error, crash.error
    assert crash.dim == 0


def test_specific_markers_win_over_the_generic_exit_message():
    """__ERR__ / __TOKERR__ carry the script's own diagnosis (wrong model,
    missing tokenizer) and must not be overwritten by 'process exit N' -- that
    generic message is what hid the real cause when #5 first surfaced."""
    e = run_out("__ERR__ no onnx model found", returncode=3)
    assert e.error == "no onnx model found", e.error

    t = run_out("__TOKERR__ tokenizer.json missing")
    assert t.error == "tokenizer error: tokenizer.json missing", t.error


def test_exit_zero_and_repeated_markers():
    """Returncode 0 and None must not synthesise an error. Repeated markers:
    the last one wins, because the scripts print progress lines before the
    final value."""
    assert run_out("__EMB__ [1.0]", returncode=0).error == ""
    assert run_out("__EMB__ [1.0]", returncode=None).error == ""
    twice = run_out("__MS__ 100\n__MS__ 7.5\n__EMB__ [1.0]")
    assert twice.ms == 7.5, twice.ms


# ─── runner._vaip_config: selects the device the run uses ──────────────────

def test_vaip_config_targets_the_requested_device(tmp_path):
    """The device is patched into passes[1].device of a copy of the PHX
    template -- the field that, pointing at the wrong target, is what made a
    CPU reference run pretend to be an NPU run (#5's failure class)."""
    path = tmp_path / "vaip_config.json"
    written = runner._vaip_config(path, "CPU")
    assert written == str(path)
    cfg = json.loads(path.read_text())
    assert cfg["passes"][1]["device"] == "CPU", cfg["passes"]


def test_writing_a_config_leaves_the_template_untouched(tmp_path):
    """The template is a module constant shared by every call. A shallow copy
    would leave the first call's device baked in for every later run, so an
    NPU run after a CPU run would silently run on CPU.

    The original value is captured BEFORE each call: checking only after the
    second call lets the second overwrite the first's damage and the
    comparison still matches, which is why an earlier draft of this test
    could not detect the mutation it exists to detect."""
    original = runner.VAIP_CONFIG_DEVICE_PHX["passes"][1]["device"]
    runner._vaip_config(tmp_path / "a.json", "CPU")
    assert runner.VAIP_CONFIG_DEVICE_PHX["passes"][1]["device"] == original,\
        "the first _vaip_config call mutated the module template"
    runner._vaip_config(tmp_path / "b.json", "NPU")
    assert runner.VAIP_CONFIG_DEVICE_PHX["passes"][1]["device"] == original,\
        "a _vaip_config call mutated the module template"
    assert json.loads((tmp_path / "b.json").read_text())["passes"][1]["device"] == "NPU"
    assert json.loads((tmp_path / "a.json").read_text())["passes"][1]["device"] == "CPU"


def test_the_vaip_template_targets_phx():
    """The template's device field is what selects the silicon. If it drifts
    (say to "stx"), every _vaip_config test stays green -- they set the device
    themselves -- while the unpatched pass[0] and the published PHX benchmark
    numbers no longer describe the same target."""
    assert runner.VAIP_CONFIG_DEVICE_PHX["passes"][1]["device"] == "phx", \
        runner.VAIP_CONFIG_DEVICE_PHX["passes"][1]


def test_custom_op_lib_path_shape():
    """ONNX Runtime loads the VitisAI custom-op library from exactly
    <site-packages>/voe/lib/libcustom_op_library.so, and status() reports
    presence from this path -- a wrong guess reads as 'stack not installed'."""
    assert runner.custom_op_lib("/sp") == "/sp/voe/lib/libcustom_op_library.so"


def test_status_answers_without_running(monkeypatch, tmp_path):
    """`embed status` is what users run when a run fails, on a machine that may
    have no NPU and no 3.12 at all: it must answer with paths and booleans,
    never by loading a model."""
    from xdna_npu import stack
    monkeypatch.setattr(stack, "find_python312", lambda: None)
    st = runner.status()
    assert st["python3.12"] is None
    assert st["vitisai_stack_installed"] is False
    assert st["custom_op_lib"] is None
    assert "embed-setup" in st["note"], st["note"]

    # a 3.12 exists but the stack is not installed in it
    monkeypatch.setattr(stack, "find_python312", lambda: "/usr/bin/python3.12")
    monkeypatch.setattr(stack, "site_packages_of", lambda py: str(tmp_path / "nope"))
    st2 = runner.status()
    assert st2["python3.12"] == "/usr/bin/python3.12"
    assert st2["vitisai_stack_installed"] is False, st2
    assert st2["custom_op_lib"] == str(tmp_path / "nope" / "voe" / "lib"
                                       / "libcustom_op_library.so")

    # the READY branch: both the dispatch package and the custom-op library exist
    sp = tmp_path / "sp"
    (sp / "ryzenai_dynamic_dispatch").mkdir(parents=True)
    (sp / "voe" / "lib").mkdir(parents=True)
    (sp / "voe" / "lib" / "libcustom_op_library.so").write_text("")
    monkeypatch.setattr(stack, "site_packages_of", lambda py: str(sp))
    st3 = runner.status()
    assert st3["vitisai_stack_installed"] is True, st3
    assert "pre-compiled" in st3["note"], st3


# ─── runner.cpu_python_with_transformers: which interpreter runs the CPU path ─

def test_a_failing_candidate_does_not_end_the_search(tmp_path, monkeypatch):
    """Candidate precedence is a behavioural choice: the explicit 3.12 slot,
    then likely venvs, then the running interpreter LAST. The FIRST candidate
    is made to FAIL so the returncode check is what decides -- a `return py`
    outside that check would hand back the failing interpreter.

    Paths are tmp files: a dropped `which`/`exists` patch then fails on a
    nonexistent path instead of probing a real system binary."""
    good = tmp_path / "goodpy"
    bad = tmp_path / "badpy"
    for p_ in (good, bad):
        p_.write_text("#!/bin/sh\n")
    monkeypatch.setattr(runner, "find_python312", lambda: None)
    monkeypatch.setattr(runner.glob, "glob", lambda pat: [str(bad)])   # sorts first
    monkeypatch.setattr(runner.shutil, "which", lambda p: None)
    # (no os.path.exists stub: bad is a REAL file, so Path(bad).exists() is
    # True on the real seam -- the stub was inert after the pathlib pass; the
    # real-off-PATH-candidate-wins arm is pinned by
    # test_off_path_candidates_are_skipped_only_when_they_do_not_exist)
    probed = []

    timeouts = []

    def fake_run(cmd, *a, **k):
        probed.append(cmd[0])
        timeouts.append(k.get("timeout"))
        r = subprocess.CompletedProcess(cmd, 0, "", "")
        r.returncode = 0 if cmd[0] == str(good) else 1
        return r

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    monkeypatch.setattr(runner.sys, "executable", str(good))   # tried last
    assert runner.cpu_python_with_transformers() == str(good), probed
    assert probed == [str(bad), str(good)], probed   # order + first one failed
    # Every probe is bounded: an unbounded `import transformers` on a broken
    # interpreter can hang for the whole interpreter startup, and the finder
    # runs on the user's foreground command.
    assert timeouts == [10, 10], timeouts


def test_the_312_candidate_is_tried_first(monkeypatch, tmp_path):
    """find_python312() is slot 1 and the AMD VitisAI stack is installed only
    under CPython 3.12, so a venv or the running interpreter must not shadow it.
    Dropping that candidate is otherwise invisible: the search still succeeds,
    and the failure shows up deeper as an import error rather than as a
    wrong-interpreter error.

    `probed` is asserted as an exact ordered list, not set membership: trying a
    later candidate first is the whole bug class here. The candidates are REAL
    files (existence decides the skip since the #96 pathlib pass moved the
    check from os.path.exists to Path.exists -- stubbing os.path.exists went
    inert); shutil.which is stubbed to None so only existence ranks them."""
    py312, venv, cur = (tmp_path / n for n in ("py312", "venv", "cur"))
    for f in (py312, venv, cur):
        f.write_text("")
    monkeypatch.setattr(runner, "find_python312", lambda: str(py312))
    monkeypatch.setattr(runner.glob, "glob", lambda pat: [str(venv)])
    monkeypatch.setattr(runner.shutil, "which", lambda p: None)
    monkeypatch.setattr(runner.sys, "executable", str(cur))
    probed = []

    def fake_run(cmd, *a, **k):
        probed.append(cmd[0])
        r = subprocess.CompletedProcess(cmd, 0, "", "")
        r.returncode = 0
        return r

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    assert runner.cpu_python_with_transformers() == str(py312), probed
    assert probed == [str(py312)], probed


def test_cpu_python_falls_back_to_the_current_interpreter(monkeypatch):
    """Nothing imports transformers: return sys.executable so the caller gets a
    clear ModuleNotFoundError from the real run, rather than an opaque 'no
    python found' from the finder."""
    monkeypatch.setattr(runner, "find_python312", lambda: None)
    monkeypatch.setattr(runner.glob, "glob", lambda pat: [])
    monkeypatch.setattr(runner.shutil, "which", lambda p: None)
    monkeypatch.setattr(runner.sys, "executable", "/current")
    # (no os.path.exists stub: the #96 pathlib pass moved the check to
    # Path(py).exists() -- the REAL filesystem is the seam, and /current does
    # not exist, so the loop skips it and the fallback answers)
    assert runner.cpu_python_with_transformers() == "/current"


def test_cpu_python_survives_an_undeterminable_home(monkeypatch):
    """Hazard pin for the two os.path.expanduser leaves in the candidate
    build (#130): ruff's autofix offers Path(...).expanduser() for exactly
    these lines, and the pathlib form RAISES RuntimeError('Could not
    determine home directory.') when $HOME is unset and the uid is absent
    from passwd -- arbitrary-uid containers, the fleet's normal deployment
    shape. Until this pin existed the same re-break left all 447 tests green
    (measured), which is why runner's leaves could not honestly cite
    test_embed's pin: that one covers embed.py's uv-default leaf only.
    Both expanduser leaves execute inside one call -- the candidate list is
    built before any interpreter is probed -- so this single pin re-breaks
    whichever leaf gets rewritten. Observable property, mirroring the
    XDNA_HOME and uv-dir pins: os.path keeps the literal `~`, the globs
    match nothing, and the finder degrades to sys.executable. No
    exception."""
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.setattr(os, "getuid", lambda: 99999999)  # uid absent from passwd
    monkeypatch.setattr(runner, "find_python312", lambda: None)
    monkeypatch.setattr(runner.glob, "glob", lambda pat: [])
    monkeypatch.setattr(runner.shutil, "which", lambda p: None)
    monkeypatch.setattr(runner.sys, "executable", "/current")
    # (no os.path.exists stub: /current does not exist, so the loop skips
    # the only candidate and the fallback answers)
    assert runner.cpu_python_with_transformers() == "/current"


def test_a_failing_probe_does_not_abort_the_search(monkeypatch):
    """One candidate raising (missing binary, timeout) must not end the search:
    a later working interpreter is still returned."""
    monkeypatch.setattr(runner, "find_python312", lambda: None)
    monkeypatch.setattr(runner.glob, "glob", lambda pat: ["/broken"])
    monkeypatch.setattr(runner.shutil, "which", lambda p: p)
    monkeypatch.setattr(runner.sys, "executable", "/current")
    # (no os.path.exists stub: which() answers for /broken, so the existence
    # arm never fires here -- the stub was inert after the pathlib pass)

    def fake_run(cmd, *a, **k):
        if cmd[0] == "/broken":
            raise OSError("No such file")
        r = subprocess.CompletedProcess(cmd, 0, "", "")
        r.returncode = 0
        return r

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    # /broken raises, so the search continues and the working interpreter is
    # returned -- an exception in one probe must not end the scan.
    assert runner.cpu_python_with_transformers() == "/current"


def test_off_path_candidates_are_skipped_only_when_they_do_not_exist(monkeypatch, tmp_path):
    """The existence arm of the candidate loop, pinned on the REAL seam
    (#96 review rounds: FIVE inert os.path.exists stubs came out of this file
    -- three in round one, two in round two -- after the pathlib pass moved
    the check to Path(py).exists(), and mutating the arm to ``not True`` left
    the whole suite green).
    A candidate that is neither on PATH nor on disk must be SKIPPED without a
    probe (no doomed subprocess spawn), while a REAL file that is merely off
    PATH must still be probed and can still win. Two mutations, both caught:
    ``not True`` (existence never skips) leaves the fallback return intact
    but probes the ghost -- named below; dropping the arm skips the real
    file -- the returned interpreter names it."""
    ghost = tmp_path / "ghost" / "bin" / "python3.12"   # deliberately NOT created
    real = tmp_path / "venv" / "bin" / "python3.12"
    real.parent.mkdir(parents=True)
    real.write_text("")
    monkeypatch.setattr(runner, "find_python312", lambda: None)
    monkeypatch.setattr(runner.glob, "glob", lambda pat: [str(ghost), str(real)])
    monkeypatch.setattr(runner.shutil, "which", lambda p: None)
    monkeypatch.setattr(runner.sys, "executable", str(tmp_path / "current"))
    probed: list[str] = []

    def fake_run(cmd, *a, **k):
        probed.append(cmd[0])
        if cmd[0] == str(ghost):
            raise FileNotFoundError(f"no such binary: {cmd[0]}")
        r = subprocess.CompletedProcess(cmd, 0, "", "")
        r.returncode = 0
        return r

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    found = runner.cpu_python_with_transformers()
    assert found == str(real), \
        f"the real off-PATH candidate must still be probed and win, got {found!r}"
    assert probed == [str(real)], \
        f"off-PATH + nonexistent {ghost} must be skipped without a probe; probed: {probed}"


def test_duplicate_candidates_are_probed_once(monkeypatch):
    """sys.executable is both an explicit last candidate and a possible venv
    member; probing twice doubles the startup cost of every CPU run."""
    monkeypatch.setattr(runner, "find_python312", lambda: "/same")
    monkeypatch.setattr(runner.glob, "glob", lambda pat: ["/same"])
    monkeypatch.setattr(runner.shutil, "which", lambda p: p)
    # (no os.path.exists stub: which() answers for /same, so the existence
    # arm never fires here -- the stub was inert after the pathlib pass)
    monkeypatch.setattr(runner.sys, "executable", "/same")
    probed = []

    def fake_run(cmd, *a, **k):
        probed.append(cmd[0])
        r = subprocess.CompletedProcess(cmd, 0, "", "")
        r.returncode = 1     # never imports: exercise the full scan
        return r

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    assert runner.cpu_python_with_transformers() == "/same"
    assert probed == ["/same"], probed


# ─── enable.py: where the fixes land ───────────────────────────────────────

def test_the_enablement_paths_are_the_system_locations():
    """Every enable test redirects these constants at tmp, so nothing else
    pins their VALUES. A wrong directory or filename keeps every redirect
    test green while the real host never receives the fix -- and the
    limits.d drop-in name decides whether pam reads it at all. Asserted as
    absolutes; this test patches nothing."""
    assert enable.LIMITS_DIR == "/etc/security/limits.d", enable.LIMITS_DIR
    assert enable.LIMITS_DROPIN == "/etc/security/limits.d/99-amd-npu.conf", enable.LIMITS_DROPIN
    assert enable.PAM_SUDO == "/etc/pam.d/sudo", enable.PAM_SUDO


# ─── enable.py ─────────────────────────────────────────────────────────────

@pytest.fixture
def no_root(monkeypatch):
    """Claim non-root so the root gate fires. The execvp guard itself is the
    autouse fixture in tests/conftest.py (#102): redefining `boom` here was a
    second home for the same safety, and a fixture in THIS file could never
    protect a test in another one."""
    monkeypatch.setattr(os, "geteuid", lambda: 1000)


def test_root_gate_refuses_without_execvp(no_root, monkeypatch):
    """Both root-requiring entry points must stop at the gate. The AssertionError
    from the patched execvp IS the pass condition: it proves the gate fired.

    xrt-smi is stubbed present on purpose: set_power_mode checks for the binary
    BEFORE the gate, so on a host without it the test would end at a
    RuntimeError and never exercise the gate (it passed locally only because
    the dev machine has xrt-smi installed)."""
    monkeypatch.setattr(enable.shutil, "which", lambda name: "/usr/bin/xrt-smi")
    with pytest.raises(AssertionError, match="re-exec"):
        enable.install_memlock_limits()
    with pytest.raises(AssertionError, match="re-exec"):
        enable.set_power_mode("performance")


def test_root_gate_message_names_the_action(monkeypatch, capsys):
    """The refusal must say WHICH action needs privilege, so the user knows what
    to sudo rather than seeing a bare permission error later."""
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    with pytest.raises(AssertionError, match="re-exec"):
        enable._ensure_root("installing memlock limits drop-in")
    err = capsys.readouterr().err
    assert "requires root" in err and "memlock" in err, err


def test_memlock_dropin_is_written_and_world_readable(monkeypatch, tmp_path):
    """As root (simulated), the drop-in must land at the limits.d path, be
    mode 0644 (pam reads it as any user), and carry the memlock lines -- an
    empty or unreadable file is the silent half of 'enable did nothing'."""
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(enable, "LIMITS_DIR", str(tmp_path / "limits.d"))
    monkeypatch.setattr(enable, "LIMITS_DROPIN",
                        str(tmp_path / "limits.d" / "99-amd-npu.conf"))
    monkeypatch.setattr(enable, "PAM_SUDO", str(tmp_path / "sudo"))

    # A restrictive umask is what makes the explicit chmod observable: under the
    # default 022 umask the file is created 0644 either way, so the assertion
    # could not distinguish "chmod ran" from "chmod was deleted". Set and
    # restore the real process umask around the call.
    prior = os.umask(0o077)
    try:
        path, note = enable.install_memlock_limits()
        assert path == str(tmp_path / "limits.d" / "99-amd-npu.conf"), path
        body = open(path).read()
        assert "memlock   unlimited" in body and "@render" in body, body
        assert os.stat(path).st_mode & 0o777 == 0o644, oct(os.stat(path).st_mode)
        assert note == "", note
    finally:
        os.umask(prior)


def test_pam_sudo_gets_pam_limits_only_when_missing(monkeypatch, tmp_path):
    """`sudo` must honour limits.d, else the drop-in has no effect for sudo
    invocations. Appending twice would corrupt the PAM stack, so an existing
    pam_limits.so line means 'add nothing'."""
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(enable, "LIMITS_DIR", str(tmp_path / "limits.d"))
    monkeypatch.setattr(enable, "LIMITS_DROPIN", str(tmp_path / "limits.d" / "x.conf"))
    pam = tmp_path / "sudo"
    monkeypatch.setattr(enable, "PAM_SUDO", str(pam))

    pam.write_text("session required pam_limits.so\n")
    _, note = enable.install_memlock_limits()
    assert note == "", note
    assert pam.read_text() == "session required pam_limits.so\n"

    pam.write_text("auth include sudo\n")
    _, note = enable.install_memlock_limits()
    assert "pam_limits.so" in note, note
    assert pam.read_text().count("pam_limits.so") == 1, pam.read_text()


def test_missing_pam_file_is_not_fatal(monkeypatch, tmp_path):
    """Arch without /etc/pam.d/sudo: the memlock drop-in is still the deliverable
    and must be reported; a missing PAM file is a note-less success, not an
    error that loses the drop-in."""
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(enable, "LIMITS_DIR", str(tmp_path / "limits.d"))
    monkeypatch.setattr(enable, "LIMITS_DROPIN", str(tmp_path / "limits.d" / "x.conf"))
    monkeypatch.setattr(enable, "PAM_SUDO", str(tmp_path / "absent"))
    path, note = enable.install_memlock_limits()
    assert os.path.exists(path), path
    assert note == "", note


def test_power_mode_needs_xrt_smi_before_root(monkeypatch):
    """xrt-smi missing -> a clear 'install the xrt package' error. This check
    runs BEFORE the root gate on purpose: telling a user to install a package
    should not require them to sudo first."""
    monkeypatch.setattr(enable.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="xrt-smi not found"):
        enable.set_power_mode("performance")


def test_bdf_is_extracted_from_examine_output():
    """configure needs the device BDF; without it xrt-smi may target another
    accelerator, and a mangled regex silently produces a device-less command."""
    assert enable._parse_bdf("Available devices: [0000:c8:00.1] amdnpu") == "0000:c8:00.1"
    assert enable._parse_bdf("no device here") is None
    assert enable._parse_bdf("[zzzz:c8:00.1]") is None      # not hex


def test_current_power_mode_reads_the_platform_report(monkeypatch):
    """Setup must not blindly reconfigure a healthy machine: read the current
    mode from the SAME `examine --report platform` output the frozen
    measurement helper parses. The probe is bounded by PROBE_TIMEOUT."""
    monkeypatch.setattr(enable.shutil, "which", lambda n: "/usr/bin/xrt-smi")
    calls = []

    def fake_run(cmd, *a, **k):
        calls.append((cmd, k))
        return subprocess.CompletedProcess(
            cmd, 0, "Device: NPU\nPower Mode : Default\n", "")

    monkeypatch.setattr(enable.subprocess, "run", fake_run)
    assert enable.current_power_mode() == "Default"
    cmd, kw = calls[0]
    assert cmd == ["/usr/bin/xrt-smi", "examine", "--report", "platform"]
    assert kw["timeout"] == enable.PROBE_TIMEOUT == 15


def test_current_power_mode_degrades_to_none_when_unreadable(monkeypatch):
    monkeypatch.setattr(enable.shutil, "which", lambda n: None)
    assert enable.current_power_mode() is None
    monkeypatch.setattr(enable.shutil, "which", lambda n: "/usr/bin/xrt-smi")
    monkeypatch.setattr(enable.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess("x", 1, "", "err"))
    assert enable.current_power_mode() is None
    monkeypatch.setattr(enable.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess("x", 0, "no mode here", ""))
    assert enable.current_power_mode() is None
    monkeypatch.setattr(enable.subprocess, "run",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("gone")))
    assert enable.current_power_mode() is None
    monkeypatch.setattr(enable.subprocess, "run",
                        lambda *a, **k: (_ for _ in ()).throw(
                            subprocess.TimeoutExpired(cmd="x", timeout=15)))
    assert enable.current_power_mode() is None


def test_set_power_mode_targets_the_bdf_and_fails_loudly(monkeypatch, tmp_path):
    """As root (simulated), the configure call must carry -d <bdf> and the
    mode, and a non-zero return must raise rather than report success -- a
    silently failed power mode leaves clocks at 'default', which is the
    slow-runs symptom rather than an obvious error."""
    monkeypatch.setattr(enable.shutil, "which", lambda name: "/usr/bin/xrt-smi")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    calls = []

    def fake_run(cmd, *a, **k):
        calls.append(cmd)
        # examine answers with the BDF the real xrt-smi prints; configure fails
        r = subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[1] == "examine":
            r.stdout = "Available devices: [0000:c8:00.1] amdnpu"
        if cmd[1] == "configure":
            r.returncode = 1
            r.stderr = "device busy"
        return r

    monkeypatch.setattr(enable.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="configure failed"):
        enable.set_power_mode("performance")
    configure = [c for c in calls if "configure" in c]
    assert configure, calls
    # exact tail: a swapped ["bdf", "-d"] is a valid-looking argv xrt-smi rejects
    assert configure[0][-2:] == ["-d", "0000:c8:00.1"], configure[0]
    assert configure[0][:4] == ["/usr/bin/xrt-smi", "configure", "--pmode",
                               "performance"], configure[0]


def test_configure_without_a_bdf_still_targets_the_mode(monkeypatch):
    """`xrt-smi examine` may print no BDF (older output format). The command
    must still carry --pmode <mode> and must not append a bare None: an
    unguarded `cmd += ["-d", bdf]` would pass the literal string None and
    xrt-smi would fail on an unknown device."""
    monkeypatch.setattr(enable.shutil, "which", lambda name: "/usr/bin/xrt-smi")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    calls = []

    def fake_run(cmd, *a, **k):
        calls.append(cmd)
        r = subprocess.CompletedProcess(cmd, 0, "", "")
        r.stdout = "no device line here" if cmd[1] == "examine" else ""
        return r

    monkeypatch.setattr(enable.subprocess, "run", fake_run)
    assert enable.set_power_mode("performance") == "performance"
    configure = [c for c in calls if "configure" in c]
    assert configure and "-d" not in configure[0], configure[0]
    assert "None" not in configure[0], configure[0]
    assert "--pmode" in configure[0] and "performance" in configure[0], configure[0]


def test_a_failed_configure_reports_whichever_stream_has_text(monkeypatch):
    """xrt-smi writes to stderr OR stdout depending on the failure. Reporting
    only one of them can raise an empty message and hide the real reason --
    which is the slow-runs symptom (clocks left at default) with no diagnosis."""
    monkeypatch.setattr(enable.shutil, "which", lambda name: "/usr/bin/xrt-smi")
    monkeypatch.setattr(os, "geteuid", lambda: 0)

    def fake_run(cmd, *a, **k):
        r = subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[1] == "examine":
            r.stdout = "Available devices: [0000:c8:00.1] amdnpu"
            return r
        r.returncode = 1
        r.stderr, r.stdout = "", "device busy: EBUSY"
        return r

    monkeypatch.setattr(enable.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="device busy: EBUSY"):
        enable.set_power_mode("performance")


def test_enable_reports_the_memlock_success_line(monkeypatch):
    """The success line is what `xdna-npu enable` prints; a broken f-string
    here loses the path the user needs for the logout reminder."""
    monkeypatch.setattr(enable, "install_memlock_limits",
                        lambda: ("/etc/security/limits.d/99-amd-npu.conf", ""))
    monkeypatch.setattr(enable, "set_power_mode", lambda mode: "performance")
    res = enable.enable()
    assert res["memlock"] == "installed /etc/security/limits.d/99-amd-npu.conf", res


def test_enable_collects_both_failures_instead_of_stopping(monkeypatch):
    """memlock and power mode are independent fixes: `enable` reports each
    outcome so one failure does not hide whether the other worked."""
    monkeypatch.setattr(enable, "install_memlock_limits",
                        lambda: (_ for _ in ()).throw(PermissionError("read-only /etc")))
    monkeypatch.setattr(enable, "set_power_mode", lambda mode: "performance")
    res = enable.enable()
    assert res["power_mode"] == "performance", res
    assert "read-only /etc" in res["memlock_error"], res
    assert "login shell" in res["note"], res


# ─── the taxonomy categories (issue #101) ────────────────────────────────────


def test_power_mode_missing_xrt_smi_is_a_stack_diagnosis(monkeypatch):
    """xrt-smi absent is "this machine is missing something" -- the doctor
    category (StackNotReadyError), NOT the device category: the remedy is an
    install, not a driver/permission fix. (The sibling test above pins the
    message text and the RuntimeError ancestry; this pins the category.)"""
    monkeypatch.setattr(enable.shutil, "which", lambda name: None)
    with pytest.raises(enable.StackNotReadyError, match="xrt-smi not found"):
        enable.set_power_mode("performance")


def test_refused_configure_is_a_device_diagnosis(monkeypatch):
    """xrt-smi ran and the device/driver refused (SET_STATE) -- the validate
    category (DeviceOperationError), NOT the stack category: the stack is
    installed, the operation was refused."""
    monkeypatch.setattr(enable.shutil, "which", lambda name: "/usr/bin/xrt-smi")
    monkeypatch.setattr(os, "geteuid", lambda: 0)

    def fake_run(cmd, *a, **k):
        r = subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[1] == "examine":
            r.stdout = "Available devices: [0000:c8:00.1] amdnpu"
            return r
        r.returncode = 1
        r.stderr = "device busy"
        return r

    monkeypatch.setattr(enable.subprocess, "run", fake_run)
    with pytest.raises(enable.DeviceOperationError, match="configure failed"):
        enable.set_power_mode("performance")


def test_enable_collects_taxonomy_failures_per_fix(monkeypatch):
    """A StackNotReadyError from one fix lands in its own `*_error` key while
    the other fix still runs -- the narrow catch (OSError + XdnaToolkitError)
    must keep collecting, not crash."""
    monkeypatch.setattr(enable, "install_memlock_limits",
                        lambda: ("/etc/security/limits.d/99-amd-npu.conf", ""))
    monkeypatch.setattr(enable, "set_power_mode",
                        lambda mode: (_ for _ in ()).throw(
                            enable.StackNotReadyError("xrt-smi not found")))
    res = enable.enable()
    assert res["memlock"].startswith("installed"), res
    assert "xrt-smi not found" in res["power_mode_error"], res


def test_enable_stops_hiding_programming_bugs(monkeypatch):
    """The pre-#101 catch was `except Exception`: a TypeError in the drop-in
    writer degraded into memlock_error like a real diagnosis. The narrow
    catch (OSError for the memlock writer, OSError + XdnaToolkitError for
    the power step) must let a bug propagate -- this is the falsifiable
    direction of the narrowing."""
    monkeypatch.setattr(enable, "install_memlock_limits",
                        lambda: (_ for _ in ()).throw(TypeError("None is not callable")))
    with pytest.raises(TypeError, match="None is not callable"):
        enable.enable()


def test_enable_memlock_catch_is_exactly_the_reachable_set(monkeypatch):
    """install_memlock_limits only touches files: a taxonomy error CANNOT
    arise there (its raise sites live in set_power_mode/export/runner), so
    catching the base on the memlock step would be dead breadth -- the
    #101 review's finding. The OSError-only catch must let a taxonomy error
    from a hypothetical miswiring propagate loudly, like any other bug."""
    monkeypatch.setattr(enable, "install_memlock_limits",
                        lambda: (_ for _ in ()).throw(
                            enable.StackNotReadyError("miswired")))
    with pytest.raises(enable.StackNotReadyError, match="miswired"):
        enable.enable()


# ─── the split made observable (#101 test plan: assert on the category) ─────


def test_enable_prints_the_stack_categorys_remedy(monkeypatch):
    """The taxonomy split must be OBSERVABLE, not just structural: a
    StackNotReadyError from the power step carries the machine-missing
    remedy (doctor) in the printed error -- the user's next step differs by
    category, which is the whole point of the two classes."""
    monkeypatch.setattr(enable, "install_memlock_limits",
                        lambda: ("/etc/security/limits.d/99-amd-npu.conf", ""))
    monkeypatch.setattr(enable, "set_power_mode",
                        lambda mode: (_ for _ in ()).throw(
                            enable.StackNotReadyError("xrt-smi not found")))
    res = enable.enable()
    assert "xdna-npu doctor" in res["power_mode_error"], res


def test_enable_prints_the_device_categorys_remedy(monkeypatch):
    """Same boundary, other arm: a DeviceOperationError (refused configure /
    wedged driver) carries the driver-state remedy (validate + dmesg), NOT
    the doctor line -- if both arms printed the same remedy the split would
    be dead abstraction."""
    monkeypatch.setattr(enable, "install_memlock_limits",
                        lambda: ("/etc/security/limits.d/99-amd-npu.conf", ""))
    monkeypatch.setattr(enable, "set_power_mode",
                        lambda mode: (_ for _ in ()).throw(
                            enable.DeviceOperationError("configure failed")))
    res = enable.enable()
    assert "xdna-npu validate" in res["power_mode_error"], res
    assert "doctor" not in res["power_mode_error"], res


def test_cpu_python_timeout_skips_the_candidate(monkeypatch):
    """A hung candidate (SubprocessError) must skip like a missing binary
    (OSError, pinned by test_a_failing_probe_does_not_abort_the_search): the
    narrowed catch covers both arms of the probe contract."""
    monkeypatch.setattr(runner, "find_python312", lambda: None)
    monkeypatch.setattr(runner.glob, "glob", lambda pat: ["/hung"])
    monkeypatch.setattr(runner.shutil, "which", lambda p: p)
    # (no os.path.exists stub: which() answers for /hung, so the existence
    # arm never fires here -- the stub was inert after the pathlib pass)
    monkeypatch.setattr(runner.sys, "executable", "/current")

    def fake_run(cmd, *a, **k):
        if cmd[0] == "/hung":
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=10)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    assert runner.cpu_python_with_transformers() == "/current"


def test_enable_does_not_print_the_same_hint_twice(monkeypatch):
    """#117 review MINOR: the timeout diagnoses already name `dmesg | grep
    amdxdna`, and appending the category remedy verbatim printed it twice.
    One diagnosis must read as ONE instruction, so only the parts the message
    does not already carry may be appended."""
    monkeypatch.setattr(enable, "install_memlock_limits",
                        lambda: ("/etc/security/limits.d/99-amd-npu.conf", ""))
    def wedged(mode):
        raise enable.DeviceOperationError(
            "xrt-smi configure did not answer within 30s -- SET_STATE is "
            "wedged (device busy? `dmesg | grep amdxdna`, or reboot)")
    monkeypatch.setattr(enable, "set_power_mode", wedged)
    res = enable.enable()
    msg = res["power_mode_error"]
    assert msg.count("dmesg") == 1, msg
    assert "xdna-npu validate" in msg, msg   # the part it lacked is still added
    assert "check driver state" in msg, msg  # the remedy prefix survives (it
    # was stripped by the old whole-string split on ", ")


def test_enable_does_not_reprint_a_command_the_message_already_names(monkeypatch):
    """Round-3 review MINOR: the per-command dedup must hold for EACH command,
    not only the dmesg-in-the-timeout case. A diagnosis already naming the
    category's own command must not print it twice -- the old substring split
    reprinted `xdna-npu doctor` (and `xdna-npu validate`) whenever the message
    carried the command but not the remedy's surrounding words."""
    monkeypatch.setattr(enable, "install_memlock_limits",
                        lambda: ("/etc/security/limits.d/99-amd-npu.conf", ""))

    def doctor_named(mode):
        raise enable.StackNotReadyError(
            "no usable NPU node; run `xdna-npu doctor` after installing xrt")

    monkeypatch.setattr(enable, "set_power_mode", doctor_named)
    msg = enable.enable()["power_mode_error"]
    assert msg.count("xdna-npu doctor") == 1, msg

    def validate_named(mode):
        raise enable.DeviceOperationError(
            "SET_STATE refused; see `xdna-npu validate` output")

    monkeypatch.setattr(enable, "set_power_mode", validate_named)
    msg = enable.enable()["power_mode_error"]
    assert msg.count("xdna-npu validate") == 1, msg
    assert "dmesg | grep amdxdna" in msg, msg     # the part it lacked is added
    assert "check driver state" in msg, msg       # under the remedy prefix


def test_enable_prints_an_unnamed_message_unchanged(monkeypatch):
    """Nothing missing -> the message IS the diagnosis: the remedy machinery
    must not wrap it (the old code's `if not missing` arm existed but its
    replacement must keep the contract -- a message naming every command is
    returned byte-for-byte)."""
    monkeypatch.setattr(enable, "install_memlock_limits",
                        lambda: ("/etc/security/limits.d/99-amd-npu.conf", ""))
    text = "wedged; run `xdna-npu validate` and check `dmesg | grep amdxdna`"

    def complete(mode):
        raise enable.DeviceOperationError(text)

    monkeypatch.setattr(enable, "set_power_mode", complete)
    assert enable.enable()["power_mode_error"] == text


def test_enable_keeps_an_oserror_diagnosis_without_a_remedy(monkeypatch):
    """`enable` catches (OSError, XdnaToolkitError) around set_power_mode, so
    an OSError really is reachable at the `_diagnose` call -- and it has NO
    taxonomy category, so it must pass through UNDECORATED. The uncovered
    line was the fall-through that keeps it that way: inventing a remedy for
    a subprocess failure would send the user to `xdna-npu validate` for a
    problem the message already names."""
    # The memlock step is stubbed so the run reaches the power step instead of
    # stopping at _ensure_root's re-exec guard (conftest blocks re-execs).
    monkeypatch.setattr(enable, "install_memlock_limits",
                        lambda: ("/etc/security/limits.d/99-amd-npu.conf", ""))

    def io_failure(mode):
        raise OSError("xrt-smi: Text file busy")

    monkeypatch.setattr(enable, "set_power_mode", io_failure)
    msg = enable.enable()["power_mode_error"]
    assert msg == "xrt-smi: Text file busy", msg


# ─── S607 (#96): the re-exec must run the sudo shutil.which resolved ────────


def test_ensure_root_reexecs_the_resolved_absolute_sudo(monkeypatch, tmp_path):
    """execvp resolves the bare `sudo` against $PATH AT EXEC TIME -- the race
    winner would re-exec this package AS ROOT (S607, #96). _ensure_root must
    exec the path shutil.which resolved. The decoy sudo on PATH is a real
    script, but there is NO MARKER ASSERTION here: os.execvp is stubbed
    (the conftest guard forbids re-execing the test process), so the decoy
    can never be spawned and a marker check would be VACUOUS. argv[0] IS
    the observable "which binary WOULD exec", and that is what the
    assertions below pin -- bare "sudo" there means execvp would resolve
    the decoy at exec time, which is the hazard (#96)."""
    decoy = tmp_path / "sudo"
    decoy.write_text("#!/bin/sh\n")
    decoy.chmod(0o755)                # executable: `which` only reports an
    # executable file, so without this the decoy is NOT actually the $PATH
    # winner the prose describes (measured: which("sudo", path=tmp_path)
    # -> None before chmod, the path after).
    real = tmp_path / "real-bin" / "sudo"
    real.parent.mkdir()
    real.write_text("#!/bin/sh\n")
    seen = {}

    def capture(file, args):        # signature == os.execvp(file, args)
        seen["argv"] = (file, list(args))

    monkeypatch.setattr(os, "execvp", capture)
    monkeypatch.setattr(os, "geteuid", lambda: 1000)    # force the re-exec path
    monkeypatch.setenv("PATH", str(tmp_path))   # the decoy sudo IS the $PATH winner
    monkeypatch.setattr(enable.shutil, "which",
                        lambda n: str(real) if n == "sudo" else None)
    enable._ensure_root("probe")
    argv_file, argv_list = seen["argv"]
    assert argv_file == str(real) and argv_list[0] == str(real)
    assert argv_list[1:] == ["-E", enable.sys.executable, "-m", "xdna_npu", "enable"]


def test_ensure_root_keeps_execvp_missing_binary_outcome(monkeypatch):
    """sudo absent: which() -> None and the bare-name fallback keeps execvp's
    own PATH-search failure (FileNotFoundError) -- the #101 'binary absent'
    fact, not a new failure class invented by the resolver."""
    seen = {}

    def capture(file, args):
        seen["argv"] = (file, list(args))

    monkeypatch.setattr(os, "execvp", capture)
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(enable.shutil, "which", lambda n: None)
    enable._ensure_root("probe")
    assert seen["argv"][0] == "sudo"


# ─── #132: an EMPTY model path means "absent", not the cwd ──────────────────


def test_run_on_cpu_empty_model_is_not_found_and_spawns_nothing(monkeypatch):
    """#132: Path("") == Path(".") and Path(".").exists() is True, so after
    #127's pathlib pass `run_on_cpu(text, "")` treated an EMPTY model path as
    a PRESENT model: it skipped the "ONNX model not found" branch, SPAWNED
    the CPU script against "" and returned the confusing
    "no __EMB__ marker ... protocol mismatch" text (measured on main with
    python=/bin/true) instead of the clean not-found error. The CLI guards
    `--model` for the --cpu branch, but run_on_cpu is the LIBRARY API: a
    direct caller got the regression, so the guard lives here (the CLI guard
    is not the single home for an API-level input -- one fact, the API's
    own contract).

    The spawn assertion is part of the pin: a rewrite that only fixes the
    ERROR STRING while still running the subprocess would pass a text-only
    assert."""
    def _boom(*a, **k):
        raise AssertionError("run_on_cpu must NOT spawn a subprocess for an "
                             "empty model path")
    monkeypatch.setattr(runner.subprocess, "run", _boom)
    for empty in ("", None):
        res = runner.run_on_cpu("hi", empty, python="/bin/true")
        assert res.error.startswith("ONNX model not found:"), (
            f"empty model path {empty!r} returned {res.error!r}: the empty\n"
            " value must mean ABSENT (Path('') == Path('.')), and nothing\n"
            " may be spawned for it")
