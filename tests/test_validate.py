"""Tests for the stack validator, focused on XRT plugin loadability (#42).

No device, no root, no package manager: the XRT CLI is replaced by a stub script
whose output is the whole input to the check.
"""
import stat


from xdna_npu.detect import NpuDevice
from xdna_npu import detect, validate

GOOD_VERSION = ("XRT build version: 2.25.0\nPID: 1\n"
                "  Version              : 2.25.0\n  Branch               : makepkg\n")
UNDEF_SYMBOL = ("undefined symbol: "
                "_ZN8xrt_core7elf_int18get_partition_sizeERKN3xrt3elfE"
                "\t(/usr/lib/libxrt_driver_xdna.so.2)")
ABI_BREAK = GOOD_VERSION + (
    "[WARNING] ERROR: Failed to open library "
    "'/usr/lib/libxrt_driver_xdna.so.2'\n"
    "/usr/lib/libxrt_driver_xdna.so.2: undefined symbol: "
    "_ZN8xrt_core7elf_int18get_partition_sizeERKN3xrt3elfE\n")


def stub(tmp_path, body, name="stub.sh"):
    """An executable that prints `body` and exits 0, like xrt-smi does.

    The output lives in a sibling data file so quoting can never distort it --
    these fixtures contain single quotes (the library path) on purpose.
    """
    data = tmp_path / (name + ".out")
    data.write_text("\n".join(body) + "\n")
    path = tmp_path / name
    path.write_text(f'#!/bin/sh\ncat "{data}"\n')
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def test_loadable_plugin_passes(tmp_path):
    ok, detail, _hint = validate._xrt_plugin_loadable(stub(tmp_path, [GOOD_VERSION]))
    assert ok and "accepted" in detail


def test_abi_mismatch_is_loud_and_actionable(tmp_path, monkeypatch):
    # pin the plugin version: the real one is host state, and an assertion
    # on it would pass here and fail where no plugin is installed.
    monkeypatch.setattr(validate, "_xrt_plugin_version", lambda: "2.21.75")
    ok, detail, hint = validate._xrt_plugin_loadable(stub(tmp_path, [ABI_BREAK]))
    assert ok is False
    assert "undefined symbol" in detail and validate.XRT_PLUGIN in detail
    # the operator must be able to act on it: both versions named, remedy given
    assert "2.25.0" in hint and "2.21.75" in hint and "rebuild" in hint.lower()
    # ...and one remedy must be runnable without root: the plugin mismatch is
    # a user-space problem, so the hint has to offer the container-local stack
    # (only the kernel module and the device node are host-side).
    assert validate.NPU_STACK_SH in hint


def test_other_plugin_failures_do_not_colour_this_check(tmp_path):
    """An unrelated plugin (FPGA, an optional lib) failing to load must not
    make the amdxdna plugin check fail — it reports the amdxdna shim only."""
    body = GOOD_VERSION + ("[WARNING] ERROR: Failed to open library "
                           "'/usr/lib/libxrt_driver_fpga.so.2'\n")
    ok, detail, _ = validate._xrt_plugin_loadable(stub(tmp_path, [body]))
    assert ok and "accepted" in detail


def test_unusable_cli_is_not_a_false_negative(tmp_path):
    """A CLI that cannot run must report "could not conclude", never flip the
    check to FAIL and never raise."""
    ok, detail, _ = validate._xrt_plugin_loadable("/nonexistent/xrt-smi")
    assert ok and "not probed" in detail


def _fake_ldd(tmp_path, body):
    """Stand in for `ldd`, resolved through the SAME seam production uses
    (shutil.which, #96 S607) so these tests are hermetic: on a runner with
    no ldd at all the probe would be skipped and the ABI assertions below
    would pass for the wrong reason.

    They do NOT pin the resolver -- the fake is both the which() answer AND
    the PATH winner, so a bare-name regression still finds it. The resolver
    is pinned by test_ldd_runs_the_resolved_absolute_path_not_a_path_decoy,
    where the two resolve to DIFFERENT binaries."""
    fake = tmp_path / "ldd"
    # /bin/cat, absolute: PATH is replaced by these tests, so a bare `cat`
    # inside the stub would not resolve.
    fake.write_text(f'#!/bin/sh\n/bin/cat "{tmp_path / "ldd.out"}"\n')
    (tmp_path / "ldd.out").write_text("\n".join(body) + "\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    return str(fake)


def test_ldd_fallback_catches_the_abi_break_without_xrt_smi(tmp_path, monkeypatch):
    """No xrt-smi on PATH (a plain CI runner): the ABI question is still
    answerable statically with `ldd -r`, which resolves symbols without
    powering on any NPU worker."""
    ldd = _fake_ldd(tmp_path, [UNDEF_SYMBOL])
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(validate.shutil, "which",
                        lambda n: ldd if n == "ldd" else None)   # no xrt-smi
    ok, detail, hint = validate._xrt_plugin_loadable()
    assert ok is False and "undefined symbol" in detail and "rebuild" in hint.lower()


def test_ldd_fallback_passes_a_clean_plugin(tmp_path, monkeypatch):
    ldd = _fake_ldd(tmp_path, ["\tlibxrt_core.so.2 => /usr/lib/libxrt_core.so.2"])
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(validate.shutil, "which",
                        lambda n: ldd if n == "ldd" else None)   # no xrt-smi
    ok, detail, _ = validate._xrt_plugin_loadable()
    assert ok and "accepted" in detail


def test_hanging_cli_does_not_hang_the_doctor(tmp_path):
    """A CLI that never answers must be bounded -- the doctor runs on every
    invocation, so an unbounded probe is a hang for the whole tool."""
    hang = tmp_path / "hang.sh"
    hang.write_text("#!/bin/sh\nsleep 30\n")
    hang.chmod(hang.stat().st_mode | stat.S_IEXEC)
    ok, detail, _ = validate._xrt_plugin_loadable(str(hang), timeout=1)
    assert ok and "TimeoutExpired" in detail


def test_core_version_parsed_from_the_cli_banner():
    assert validate._xrt_core_version(GOOD_VERSION) == "2.25.0"
    assert validate._xrt_core_version("nothing here") == "?"


def test_plugin_version_reads_the_soname(monkeypatch):
    """The plugin version comes from the file on disk, not from a package
    manager, so it is pinned rather than inherited from the host: a machine
    without the plugin must yield "?" instead of inventing one."""
    monkeypatch.setattr(validate.glob, "glob",
                        lambda _p: ["/usr/lib/libxrt_driver_xdna.so.2.21.75"])
    assert validate._xrt_plugin_version() == "2.21.75"
    monkeypatch.setattr(validate.glob, "glob", lambda _p: [])
    assert validate._xrt_plugin_version() == "?"


def test_hint_stays_useful_when_plugin_version_is_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(validate, "_xrt_plugin_version", lambda: "?")
    ok, _detail, hint = validate._xrt_plugin_loadable(stub(tmp_path, [ABI_BREAK]))
    assert ok is False and "version unknown" in hint and "2.25.0" in hint


def _dev():
    return NpuDevice(pci_address="0000:c9:00.1", vendor_id=0x1022, device_id=0x1502,
                     driver="amdxdna", sysfs_path=None, device_node=None,
                     codename=None, xdna_gen=None, aie_family=None, aie_info=None,
                     firmware_loaded=None, firmware_files=[])


def _check_for(plugin_stub, monkeypatch):
    """Run the full stack validation with the plugin checks pinned."""
    monkeypatch.setattr(validate, "_xrt_plugin_present", lambda: True)
    monkeypatch.setattr(validate, "_xrt_plugin_loadable", plugin_stub)
    return validate.validate_stack(_dev())


def test_validate_stack_surfaces_the_unloadable_plugin(monkeypatch):
    checks = _check_for(lambda: (False, "refuses to load", "rebuild the plugin"),
                       monkeypatch)
    plugin = [c for c in checks if c.name == "XRT amdxdna plugin"]
    assert len(plugin) == 1 and plugin[0].status.name == "FAIL"
    assert plugin[0].hint                      # a FAIL must carry a remedy


def test_validate_stack_passes_when_loadable(monkeypatch):
    checks = _check_for(lambda: (True, "accepted by the XRT runtime", ""),
                       monkeypatch)
    plugin = [c for c in checks if c.name == "XRT amdxdna plugin"][0]
    assert plugin.status.name == "PASS" and "accepted" in plugin.detail


def test_missing_plugin_still_fails_with_install_hint(monkeypatch):
    monkeypatch.setattr(validate, "_xrt_plugin_present", lambda: False)
    plugin = [c for c in validate.validate_stack(_dev())
              if c.name == "XRT amdxdna plugin"][0]
    assert plugin.status.name == "FAIL" and "pacman" in plugin.hint


def test_detect_fallback_delegates_to_ioctl_discovery(monkeypatch):
    """"which accel node is usable" has one home (xdna_npu.ioctl.find_device_node:
    sorted glob + os.access R|W). detect used to re-inline that loop, so the
    two could drift on what "usable" means. Stubbing IT must drive detect."""
    # detect imports it bound (from .ioctl import find_device_node), so the name
    # that must be stubbed is detect's. That is exactly the claim here: detect
    # calls the shared function instead of re-inlining a glob+access loop --
    # had the loop still been local, this stub would be inert and the real
    # device on the box would come back instead of accel7.
    monkeypatch.setattr(detect, "find_device_node", lambda: "/dev/accel/accel7")
    # the fake node does not exist, so the live ioctl queries must be stubbed too
    # (detect catches only NpuIoctlError; os.open of a vanished node would raise
    # FileNotFoundError -- a TOCTOU edge case tracked under #86, not here)
    monkeypatch.setattr(detect, "query_aie_metadata", lambda n: None)
    monkeypatch.setattr(detect, "query_firmware_version", lambda n: None)
    # no PCI match -> the fallback path is the only way to get a node
    monkeypatch.setattr(detect, "_find_accel_pci", lambda: None)
    dev = detect.detect()
    assert dev.device_node == "/dev/accel/accel7"


def test_memlock_limit_degrades_to_unknown(monkeypatch):
    """The #101 narrowing: only (ImportError, OSError) is reachable reading
    RLIMIT_MEMLOCK, and both degrade to -2 -- the "could not conclude" value
    validate renders as WARN, never as FAIL or a crash."""
    def refuse(*_a):
        raise OSError("getrlimit refused")

    monkeypatch.setattr("resource.getrlimit", refuse)
    assert validate._memlock_limit() == -2

    # the other reachable arm: the stdlib module itself absent
    import sys
    monkeypatch.setitem(sys.modules, "resource", None)  # `import resource` -> ImportError
    assert validate._memlock_limit() == -2


# ─── S607 (#96): $PATH must not decide which binary runs ────────────────────


def test_pacman_runs_the_resolved_absolute_path_not_a_path_decoy(monkeypatch, tmp_path):
    """_pacman_installed's which() gate already resolved pacman -- invoking
    the bare name anyway re-raced $PATH (S607): a decoy `pacman` earlier on
    PATH that answers 'not installed' would flip a real PASS into a FAIL.
    The resolved absolute path must be what runs; the decoy drops a marker
    file, so old code (bare "pacman") executes it and fails both asserts."""
    def script(path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o755)
        return str(path)

    script(tmp_path / "pacman",
                   f': > "{tmp_path / "decoy-ran"}"\nexit 1\n')
    real = script(tmp_path / "real-bin" / "pacman", "exit 0\n")
    monkeypatch.setenv("PATH", str(tmp_path))  # the decoy wins $PATH
    monkeypatch.setattr(validate.shutil, "which",
                        lambda n: real if n == "pacman" else None)
    assert validate._pacman_installed("xrt-xdna") is True   # REAL subprocess
    assert not (tmp_path / "decoy-ran").exists()            # the decoy never ran


def test_ldd_runs_the_resolved_absolute_path_not_a_path_decoy(monkeypatch, tmp_path):
    """S607 (#96) in the shape ruff CANNOT see: argv[0] was hidden behind
    `probe = ["ldd", ...]`, so the rule never inspected it and PR #123's
    claim "every subprocess site execs an absolute path" was false. A decoy
    `ldd` earlier on PATH injects its OWN text into the ABI verdict the
    doctor prints -- here it claims the plugin has an undefined symbol, so
    bare-name code reports a break that does not exist and tells the operator
    to rebuild a stack that is fine. The pinned ldd answers cleanly."""
    def script(path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o755)
        return str(path)

    script(tmp_path / "ldd",
           f': > "{tmp_path / "decoy-ran"}"\n'
           f'echo "{validate.XRT_PLUGIN}: undefined symbol: fake_break"\n')
    real = script(tmp_path / "real-bin" / "ldd",
                  'echo "\tlibxrt_core.so.2 => /usr/lib/libxrt_core.so.2"\n')
    monkeypatch.setenv("PATH", str(tmp_path))            # the decoy wins $PATH
    monkeypatch.setattr(validate.shutil, "which",
                        lambda n: real if n == "ldd" else None)
    ok, detail, _hint = validate._xrt_plugin_loadable()   # REAL subprocess
    assert ok is True and "accepted" in detail            # the real ldd answered
    assert "fake_break" not in detail                     # the decoy did NOT
    assert not (tmp_path / "decoy-ran").exists()          # and never executed


def test_absent_ldd_keeps_the_could_not_conclude_arm(monkeypatch, tmp_path):
    """S607 left `probe = [ldd or "ldd", ...]` -- the fallback is deliberate,
    not a hole: when which() finds nothing, exec's own FileNotFoundError IS
    #101's "binary absent" fact, and it must reach the SAME arm an absent
    tool always did ("plugin load not probed"), never a crash and never a
    guessed "accepted". Deleting the `or "ldd"` would pass None into argv[0]
    -- a TypeError, a NEW failure class the taxonomy says must not be
    invented -- and nothing else in the suite notices, which is exactly why
    this is pinned here."""
    monkeypatch.setattr(validate.shutil, "which", lambda n: None)  # no xrt-smi
    monkeypatch.setenv("PATH", str(tmp_path))                      # no ldd either
    ok, detail, _hint = validate._xrt_plugin_loadable()
    assert ok is True and detail == "plugin load not probed (FileNotFoundError)"
