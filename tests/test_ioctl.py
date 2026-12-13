"""Device-independent tests for xdna_npu.ioctl (#86).

Nothing here opens /dev/accel or needs the XRT stack: the pure parts (_IOC bit
math, struct layout) are pinned directly, and the syscall path is faked at the
`fcntl.ioctl` / `_query` seam. The tmp-file-as-node trick works because the code
only needs an openable path for the fd.
"""

import os
import ctypes

import pytest

from xdna_npu import ioctl


# ─── the ioctl number itself ─────────────────────────────────────────────────

def test_ioc_bits_match_the_linux_layout():
    """_IOC encodes dir|size|type|nr; the kernel decodes the same bits, so a
    typo in a shift silently asks the driver for an unrelated command. Pinned
    both ways: the decode round-trips, and the known-good absolute value is
    asserted (0xc0106447 is what a working amdxdna call accepts on this box)."""
    val = ioctl._IOC(ioctl._IOC_READ | ioctl._IOC_WRITE, ord("d"), 0x40 + 7, 16)
    assert val == ioctl.DRM_IOCTL_AMDXDNA_GET_INFO == 0xC0106447, hex(val)
    # decode the way the kernel does
    assert (val >> 30) == ioctl._IOC_READ | ioctl._IOC_WRITE
    assert (val >> 8) & 0xFF == ord("d")
    assert (val >> 16) & 0x3FFF == 16
    assert val & 0xFF == 0x40 + 7


def _sizeof(cls):
    return ctypes.sizeof(cls)


def test_struct_sizes_match_the_kernel_abi():
    """ctypes mirrors of kernel structs. If a field type drifts, the struct size
    drifts, and `buffer_size` sent to the driver stops matching what the kernel
    expects: the driver either rejects the call or reads the wrong bytes. These
    sizes come from the kernel headers (amdxdna_drm_query_aie_version/tile_meta,
    amdxdna_drm_get_info) and are what a live query on this machine returns
    sensible geometry for, so they are the measured truth, not a guess."""
    assert _sizeof(ioctl._QueryAieTileMeta) == 16   # 5 x u16 + pad[3]
    assert _sizeof(ioctl._QueryAieMeta) == 64       # u32 + 2xu16 + 2xu32 + 3 tile metas
    assert _sizeof(ioctl._GetInfo) == 16            # u32 + u32 + u64


def test_field_offsets_are_the_declared_order():
    """Size equality alone would not catch two swapped fields of the same type
    (u16 cols / u16 rows), which would invert cols and rows -- the XDNA 1 vs XDNA
    2 verdict reads cols. The declared field ORDER pins that."""
    assert [f[0] for f in ioctl._QueryAieMeta._fields_][:5] == [
        "col_size", "cols", "rows", "v_major", "v_minor"]
    assert [f[0] for f in ioctl._QueryAieMeta._fields_][5:] == ["core", "mem", "shim"]
    assert [f[0] for f in ioctl._QueryAieTileMeta._fields_] == [
        "row_count", "row_start", "dma_channel_count", "lock_count",
        "event_reg_count", "pad"]


# ─── device-node discovery ──────────────────────────────────────────────────

# Discovery reads ioctl.DEV_ACCEL_GLOB, so a test can point it at a tmp tree
# of stand-in nodes. One test uses a real chmod to prove the W_OK half of the
# availability rule rather than patching os.access into agreement.


def test_discovery_glob_matches_the_driver_node_paths():
    """The glob PATTERN is what this pins: the driver exposes /dev/accel/accelN,
    and a pattern that stops matching (typo, wrong directory) makes discovery
    return None on a machine that has a device -- reported as "no NPU".
    Stubbing glob in other tests means nothing there checks the pattern."""
    import fnmatch

    names = ["/dev/accel/accel0", "/dev/accel/accel1", "/dev/accel/accel12",
             "/dev/accel/foo", "/dev/accelX", "/sys/class/accel/accel0"]
    hits = [n for n in names if fnmatch.fnmatch(n, ioctl.DEV_ACCEL_GLOB)]
    assert hits == ["/dev/accel/accel0", "/dev/accel/accel1",
                    "/dev/accel/accel12"], hits


def test_find_device_node_skips_an_unwritable_node(monkeypatch, tmp_path):
    """Sorted glob + os.access(R|W): the first *usable* node wins, and a node
    that exists but is not read+writeable must be skipped, not reported. The
    glob is faked (the paths are real tmp files), and non-writability is real
    chmod -- not a patched os.access, which would make the test tautological."""
    nodes = [tmp_path / "accel2", tmp_path / "accel0", tmp_path / "accel1"]
    for n in nodes:
        n.write_text("")
    (nodes[1]).chmod(0o444)   # readable, not writable -> must be skipped
    if os.access(str(nodes[1]), os.W_OK):
        # uid 0 ignores the mode bits, so "unwritable" cannot be expressed as
        # a permission on a root runner (common for docker-based CI): skip
        # rather than fail. The rest of the test still cannot run meaningfully.
        pytest.skip("running as root: file modes cannot make a node unwritable")
    seen_pat = []
    def fake_glob(pat):
        seen_pat.append(pat)
        return [str(n) for n in nodes]
    monkeypatch.setattr(ioctl.glob, "glob", fake_glob)
    # real sorted() order is accel0 < accel1 < accel2 (string sort)
    assert ioctl.find_device_node() == str(nodes[2]), "accel0 unwritable, accel1 next?"
    assert seen_pat == [ioctl.DEV_ACCEL_GLOB], seen_pat  # the body uses the constant
    (nodes[1]).chmod(0o644)
    assert ioctl.find_device_node() == str(nodes[1]), "now accel1 is the lowest usable"


def test_find_device_node_none_when_nothing_accessible(monkeypatch):
    monkeypatch.setattr(ioctl.glob, "glob", lambda pat: [])
    assert ioctl.find_device_node() is None


# ─── the syscall wrapper ────────────────────────────────────────────────────

def test_query_builds_the_get_info_payload(monkeypatch):
    """_query must send param + the buffer's real size + a non-null buffer pointer
    under the GET_INFO ioctl number."""
    seen = {}

    def fake_ioctl(fd, code, gi):
        seen.update(fd=fd, code=code, param=gi.param,
                    buffer_size=gi.buffer_size, nonzero=gi.buffer != 0)
        return 0

    monkeypatch.setattr(ioctl.fcntl, "ioctl", fake_ioctl)
    buf = (ctypes.c_uint32 * 4)()
    ioctl._query(7, ioctl.DRM_AMDXDNA_QUERY_FIRMWARE_VERSION, buf, node="/x")
    assert seen["code"] == ioctl.DRM_IOCTL_AMDXDNA_GET_INFO
    assert seen["param"] == ioctl.DRM_AMDXDNA_QUERY_FIRMWARE_VERSION
    assert seen["buffer_size"] == ctypes.sizeof(buf) == 16
    assert seen["nonzero"], "buffer pointer must be set"


def test_query_wraps_oserror_into_npu_ioctl_error(monkeypatch):
    """An Errno message alone would leak a bare OSError to callers that only
    handle NpuIoctlError (detect.py catches that type)."""
    def boom(fd, code, gi):
        raise OSError(13, "Permission denied")

    monkeypatch.setattr(ioctl.fcntl, "ioctl", boom)
    buf = (ctypes.c_uint32 * 4)()
    with pytest.raises(ioctl.NpuIoctlError, match="Permission denied"):
        ioctl._query(7, 1, buf, node="/dev/accel/accel0")


def test_queries_require_a_node(monkeypatch):
    """No device -> the stack-not-ready category (the machine is missing the
    node -- same diagnosis as engine/backends.py's no-node gate, NOT the
    device leaf: with no node there is no driver to refuse a query), and not
    a TypeError from os.open(None)."""
    monkeypatch.setattr(ioctl, "find_device_node", lambda: None)
    for q in (ioctl.query_aie_metadata, ioctl.query_firmware_version):
        with pytest.raises(ioctl.StackNotReadyError, match="no accessible"):
            q()


def test_queries_pass_the_drivers_own_param_numbers(monkeypatch, tmp_path):
    """The param NUMBER is half the ABI contract: the driver answers GET_INFO
    with the payload for whichever DRM_AMDXDNA_* constant it is given. Swapping
    AIE for FIRMWARE compiles, runs, and fills the wrong struct -- cols/rows
    come back as four u32s, so the XDNA 1/2 verdict and tile geometry are
    wrong numbers rather than an error. The fakes below record the param so
    the mapping from query -> param is pinned, not assumed."""
    seen = []

    def record(fd, param, buf, *, node):
        seen.append((param, type(buf).__name__))
        buf.cols, buf.rows, buf.col_size, buf.v_major, buf.v_minor = 5, 16, 4096, 1, 5

    monkeypatch.setattr(ioctl, "_query", record)
    node = tmp_path / "accel0"
    node.write_text("")
    ioctl.query_aie_metadata(str(node))
    assert seen == [(ioctl.DRM_AMDXDNA_QUERY_AIE_METADATA, "_QueryAieMeta")], seen
    assert ioctl.DRM_AMDXDNA_QUERY_AIE_METADATA == 1, "AIE metadata is param 1"
    assert ioctl.DRM_AMDXDNA_QUERY_FIRMWARE_VERSION == 8, \
        "firmware is DRM_AMDXDNA_QUERY_FIRMWARE_VERSION = 8 (amdxdna_accel.h)"

    seen.clear()
    def record_fw(fd, param, buf, *, node):
        seen.append((param, len(buf)))
        for i, v in enumerate((1, 5, 5, 391)):
            buf[i] = v

    monkeypatch.setattr(ioctl, "_query", record_fw)
    ioctl.query_firmware_version(str(node))
    assert seen == [(ioctl.DRM_AMDXDNA_QUERY_FIRMWARE_VERSION, 4)], seen
    assert ioctl.DRM_AMDXDNA_QUERY_AIE_METADATA != ioctl.DRM_AMDXDNA_QUERY_FIRMWARE_VERSION


def test_query_aie_metadata_maps_struct_to_dataclass(monkeypatch, tmp_path):
    """The whole point of the module: kernel bytes -> AieInfo. Faked at _query so
    the ctypes buffer is filled with known values, then the mapping is checked
    field by field (a swapped cols/rows would flip the XDNA 1/2 verdict)."""
    def fill(fd, param, buf, *, node):
        buf.cols, buf.rows, buf.col_size = 5, 16, 4096
        buf.v_major, buf.v_minor = 1, 5
        buf.core.row_count, buf.core.lock_count = 64, 8

    monkeypatch.setattr(ioctl, "_query", fill)
    node = tmp_path / "accel0"
    node.write_text("")
    aie = ioctl.query_aie_metadata(str(node))
    assert (aie.cols, aie.rows, aie.col_size) == (5, 16, 4096), aie
    assert (aie.aie_version_major, aie.aie_version_minor) == (1, 5)
    assert aie.aie_version == "1.5", aie.aie_version


def test_query_firmware_version_maps_four_u32s(monkeypatch, tmp_path):
    def fill(fd, param, buf, *, node):
        for i, v in enumerate((1, 5, 5, 391)):
            buf[i] = v

    monkeypatch.setattr(ioctl, "_query", fill)
    node = tmp_path / "accel0"
    node.write_text("")
    fw = ioctl.query_firmware_version(str(node))
    assert str(fw) == "1.5.5.391", str(fw)
    assert (fw.major, fw.minor, fw.patch, fw.build) == (1, 5, 5, 391)


def test_params_close_the_fd_on_error(monkeypatch, tmp_path):
    """Both queries open an fd; if _query raises, the finally must still close
    it (a leak per retry would exhaust fds on a long-running doctor)."""
    opened, closed = [], []
    node = tmp_path / "accel0"
    node.write_text("")
    monkeypatch.setattr(ioctl.os, "open", lambda path, mode: opened.append(path) or 3)
    monkeypatch.setattr(ioctl.os, "close", lambda fd: closed.append(fd))
    def boom(fd, param, buf, *, node):
        raise ioctl.NpuIoctlError("nope")
    monkeypatch.setattr(ioctl, "_query", boom)
    with pytest.raises(ioctl.NpuIoctlError):
        ioctl.query_aie_metadata(str(node))
    assert opened == [str(node)], opened
    assert closed == [3], closed        # the finally MUST have closed the fd
