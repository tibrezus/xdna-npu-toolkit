"""#179: XDNA 2 (Strix / AIE2P) is a first-class target, device-free.

Covers the XDNA 2 branch of detect/verdict/validate with fake sysfs + ioctl,
the verdict's overlay-path caveat text, the kernel-target report and the
engine's refusal of an AIE2-compiled family on an AIE2P device (and vice versa).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from engine import backends, cli as ecli, compile as compile_mod, npu_geometry
from engine.models import ModelSpec
from xdna_npu import detect, machine, validate
from xdna_npu.ioctl import AieInfo, FirmwareVersion
from xdna_npu.validate import Status
from xdna_npu.verdict import assess

ROOT = Path(__file__).resolve().parents[1]


def _fake_xdna2(monkeypatch, tmp_path):
    """Fake sysfs + ioctl for a Strix Point (0x17f0, 8 cols, AIE2P) device."""
    pci = tmp_path / "sys" / "bus" / "pci" / "devices"
    d = tmp_path / "sys" / "devices" / "pci-x2" / "0000:c8:00.1"
    d.mkdir(parents=True)
    (d / "class").write_text("0x118000\n")
    (d / "vendor").write_text("0x1022\n")
    (d / "device").write_text("0x17f0\n")
    (d / "driver").symlink_to("../../../../drivers/amdxdna")
    pci.mkdir(parents=True)
    (pci / "0000:c8:00.1").symlink_to(d)
    devdir = tmp_path / "dev" / "accel"
    devdir.mkdir(parents=True)
    (devdir / "accel0").write_text("")
    fwdir = tmp_path / "lib" / "firmware" / "amdnpu" / "17f0_00"
    fwdir.mkdir(parents=True)
    (fwdir / "amdxdna_fw_17f0.bin").write_text("")
    monkeypatch.setattr(detect, "_PCI_BASE", str(pci))
    monkeypatch.setattr(detect, "DEV_ACCEL_BASE", str(devdir))
    monkeypatch.setattr(detect, "_FIRMWARE_BASE", str(tmp_path / "lib" / "firmware" / "amdnpu"))
    monkeypatch.setattr(detect, "find_device_node", lambda: str(devdir / "accel0"))
    aie = AieInfo(cols=8, rows=16, col_size=4096,
                  aie_version_major=2, aie_version_minor=0)
    monkeypatch.setattr(detect, "query_aie_metadata", lambda node=None: aie)
    monkeypatch.setattr(detect, "query_firmware_version",
                        lambda node=None: FirmwareVersion(2, 0, 0, 1))
    return detect.detect()


def test_detect_xdna2_from_fake_sysfs_and_ioctl(monkeypatch, tmp_path):
    dev = _fake_xdna2(monkeypatch, tmp_path)
    assert dev.xdna_gen == "XDNA 2"
    assert dev.aie_family == "AIE2P"
    assert dev.codename == "Strix Point"
    assert dev.device_id == 0x17F0
    assert dev.aie_info is not None and dev.aie_info.cols == 8
    assert str(dev.firmware_loaded) == "2.0.0.1"


def test_verdict_xdna2_names_the_overlay_path_and_its_caveat(monkeypatch, tmp_path):
    dev = _fake_xdna2(monkeypatch, tmp_path)
    v = assess(dev)
    assert v.can_run_llm is True
    assert v.summary == "LLM-CAPABLE (XDNA 2)"
    assert "FastFlowLM" in v.detail and "Lemonade" in v.detail
    assert "overlay" in v.detail
    assert "compiler is not open" in v.detail
    assert "AIE2 (XDNA 1), not AIE2P" in v.detail
    assert "flm" in v.recommendation and "aie2p" in v.recommendation


def test_validate_and_doctor_on_an_xdna2_device(monkeypatch, tmp_path):
    dev = _fake_xdna2(monkeypatch, tmp_path)
    monkeypatch.setattr(validate, "memlock_limit", lambda: -1)
    monkeypatch.setattr(validate, "memlock_dropin_installed", lambda: False)
    monkeypatch.setattr(validate, "_pacman_installed", lambda pkg: True)
    monkeypatch.setattr(validate.shutil, "which",
                        lambda n: "/usr/bin/xrt-smi" if n == "xrt-smi" else None)
    monkeypatch.setattr(validate, "_xrt_plugin_present", lambda: True)
    monkeypatch.setattr(validate, "_xrt_plugin_loadable",
                        lambda: (True, "xrt-smi printed a plugin line", ""))
    checks = validate.validate_stack(dev)
    assert not [c for c in checks if c.status is Status.FAIL], checks
    monkeypatch.setattr(machine, "detect", lambda: dev)
    rep = machine.machine_report()
    data = rep.to_dict()
    assert data["device"]["xdna_gen"] == "XDNA 2"
    assert data["device"]["aie_family"] == "AIE2P"
    assert data["device"]["aie_cols"] == 8
    assert data["verdict"]["can_run_llm"] is True


def test_kernel_target_problem_matrix():
    assert npu_geometry.kernel_target_problem("aie2", "XDNA 1") is None
    assert npu_geometry.kernel_target_problem("aie2p", "XDNA 2") is None
    p = npu_geometry.kernel_target_problem("aie2", "XDNA 2")
    assert p and "needs aie2p" in p and "XDNA 2" in p
    p = npu_geometry.kernel_target_problem("aie2p", "XDNA 1")
    assert p and "needs aie2" in p
    # unknown generation: no mismatch is established -> nothing to refuse
    assert npu_geometry.kernel_target_problem("aie2", None) is None
    assert npu_geometry.kernel_target_problem("aie2p", None) is None
    p = npu_geometry.kernel_target_problem("aie3", "XDNA 1")
    assert p and "unknown kernel target" in p
    assert npu_geometry.kernel_target_for_generation("XDNA 2") == "aie2p"
    assert npu_geometry.kernel_target_for_generation(None) is None


def test_kernel_target_status_lines():
    assert "runs on this XDNA 1 device" in npu_geometry.kernel_target_status("XDNA 1")
    assert "device generation not detected" in npu_geometry.kernel_target_status(None)
    mism = npu_geometry.kernel_target_status("XDNA 2")
    assert "MISMATCH" in mism and "needs aie2p" in mism


def test_npu_adapter_refuses_aie2_kernels_on_an_xdna2_device(monkeypatch):
    monkeypatch.setattr(npu_geometry, "machine_generation", lambda: "XDNA 2")
    spec = ModelSpec(alias="minilm", hf_id="x", dim=384, max_seq=64,
                     pooling="mean", normalize=True, npu="bert384")
    adapter = backends.NpuModelAdapter(spec)
    with pytest.raises(backends.StackNotReadyError) as ei:
        adapter.embed(spec, ["hello"])
    msg = str(ei.value)
    assert "minilm" in msg and "aie2" in msg and "needs aie2p" in msg


def test_npu_adapter_checks_the_compiled_family_manifest_target(monkeypatch, tmp_path):
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path))
    manifest = {
        "family": "bert-384-1536", "target": "aie2p", "M": 4096, "batch": 64,
        "max_seq": 64, "hidden": 384, "intermediate": 1536,
        "shapes": [{"name": n, "K": k, "N": n_, "xclbin": f"{n}.xclbin",
                    "insts": f"{n}.insts.bin", "xclbin_bytes": 10,
                    "insts_bytes": 4, "xclbin_sha256": "0" * 64}
                   for n, k, n_ in (("qkvfused", 384, 1152), ("o", 384, 384),
                                    ("ffn1", 384, 1536), ("ffn2", 1536, 384))],
        "models": [{"alias": "x", "hf_id": "x", "pooling": "mean",
                    "n_heads": 12, "n_layers": 12}],
    }
    compile_mod.write_manifest(manifest, tmp_path / "bert-384-1536" / "manifest.json")
    assert backends.kernel_target_of("bert-384-1536") == "aie2p"
    assert backends.kernel_target_of("bert384") == "aie2"
    monkeypatch.setattr(npu_geometry, "machine_generation", lambda: "XDNA 1")
    spec = ModelSpec(alias="x", hf_id="x", dim=384, max_seq=64,
                     pooling="mean", normalize=True, npu="bert-384-1536")
    with pytest.raises(backends.StackNotReadyError, match="needs aie2"):
        backends.NpuModelAdapter(spec).embed(spec, ["hello"])
    monkeypatch.setattr(npu_geometry, "machine_generation", lambda: "XDNA 2")
    monkeypatch.setattr(backends, "_family_for",
                        lambda name: (_ for _ in ()).throw(RuntimeError("loaded")))
    with pytest.raises(RuntimeError, match="loaded"):
        backends.NpuModelAdapter(spec).embed(spec, ["hello"])


def test_info_reports_the_kernel_target_and_flags_a_mismatch(capsys, monkeypatch):
    monkeypatch.setattr(ecli, "npu_device_node", lambda: None)
    monkeypatch.setattr(ecli, "gpu_name", lambda: "")
    monkeypatch.setattr(ecli, "machine_generation", lambda: "XDNA 1")
    ecli.cmd_info(None)
    out = capsys.readouterr().out
    assert "kernels      : aie2" in out and "runs on this XDNA 1 device" in out
    monkeypatch.setattr(ecli, "machine_generation", lambda: "XDNA 2")
    ecli.cmd_info(None)
    out = capsys.readouterr().out
    assert "MISMATCH on this XDNA 2 device (needs aie2p)" in out


def test_cli_compile_target_auto_follows_the_device_generation(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(compile_mod, "compile_model",
                        lambda model, **kw: (seen.append(kw),
                                             compile_mod.CompileResult(
                                                 alias=model, family="f",
                                                 manifest_path="/tmp/m.json",
                                                 shapes=(), reused=False))[1])
    monkeypatch.setattr(ecli, "machine_generation", lambda: "XDNA 2")
    ecli.main(["compile", "some/model"])
    assert seen[-1]["target"] == "aie2p"
    monkeypatch.setattr(ecli, "machine_generation", lambda: None)
    ecli.main(["compile", "some/model"])
    assert seen[-1]["target"] == "aie2"
    ecli.main(["compile", "some/model", "--target", "aie2p"])
    assert seen[-1]["target"] == "aie2p"
    assert "target aie2p" in capsys.readouterr().out
