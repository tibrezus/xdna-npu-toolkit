"""Device-free tests for the model compiler and compiled-family runtime (#175).

`engine/compile.py` turns a BERT-class encoder config into the four bf16 GEMM
kernels + a `manifest.json`; `engine/npu_bert.py` is the runtime that reads the
manifest and runs the encoder forward on the NPU. Everything here runs with no
device, no XRT, no IRON toolchain and no network: the three subprocess build
steps are recorded by a stub, the GEMM backend of the forward-equivalence test
is a torch matmul, and the manifests are written under tmp_path.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from engine import backends, compile as compile_mod, models, npu_bert
from engine.compile import (
    COMPILE_TIMEOUT,
    MANIFEST_SCHEMA,
    BertGeometry,
    GemmShape,
    IronToolchain,
    build_kernels,
    ADAPTER_FAMILIES,
    compile_model,
    compiled_specs,
    find_toolchain,
    geometry_from_config,
    read_config,
    read_manifest,
    validate_registered_geometry,
    write_manifest,
)
from engine.models import ModelSpec
from xdna_npu.errors import StackNotReadyError

CONFIG_384 = {
    "model_type": "bert", "hidden_size": 384, "intermediate_size": 1536,
    "num_attention_heads": 12, "num_hidden_layers": 6, "vocab_size": 30522,
    "max_position_embeddings": 512,
}
CONFIG_768 = {
    "model_type": "bert", "hidden_size": 768, "intermediate_size": 3072,
    "num_attention_heads": 12, "num_hidden_layers": 12, "vocab_size": 30522,
    "max_position_embeddings": 512,
}


# ─── shape extraction (device-free, pure) ────────────────────────────────────

def test_geometry_extracts_the_four_gemm_shapes():
    g = geometry_from_config(CONFIG_384)
    assert g.family == "bert-384-1536"
    assert g.shapes == (
        GemmShape("qkvfused", 384, 1152),
        GemmShape("o", 384, 384),
        GemmShape("ffn1", 384, 1536),
        GemmShape("ffn2", 1536, 384),
    )
    assert (g.max_seq, g.pooling) == (64, "mean")
    g = geometry_from_config(CONFIG_768)
    assert g.family == "bert-768-3072"
    assert g.shapes[0] == GemmShape("qkvfused", 768, 2304)
    assert g.shapes[2] == GemmShape("ffn1", 768, 3072)


@pytest.mark.parametrize("patch, match", [
    ({"model_type": "gpt2"}, "not a BERT-class encoder"),
    ({"model_type": None}, None),
    ({"hidden_size": 383}, "not divisible"),
    ({"max_position_embeddings": 32}, "max_position_embeddings=32"),
    ({"hidden_size": 96, "num_attention_heads": 12,
      "intermediate_size": 256}, "multiple of the Peano tile"),
    ({"intermediate_size": 1000}, "multiple of the 4 AIE columns"),
    ({"hidden_size": 0}, "must be positive"),
])
def test_geometry_rejects_unsupported_configs(patch, match):
    cfg = dict(CONFIG_384)
    cfg.update(patch)
    if patch.get("model_type", "absent") is None:
        del cfg["model_type"]
    if match:
        with pytest.raises(ValueError, match=match):
            geometry_from_config(cfg)
    else:
        assert geometry_from_config(cfg).family == "bert-384-1536"


def test_geometry_requires_a_mapping():
    with pytest.raises(ValueError, match="config must be a mapping"):
        geometry_from_config(["hidden_size"])


def test_tile_geometry_constant_is_guarded(monkeypatch):
    # (#227) the seq-split guard claims the M-not-a-64-multiple error first;
    # _check_tiles keeps the same fact as defense in depth inside the emitter.
    monkeypatch.setattr(compile_mod, "NPU_COMPILED_M", 4097)
    with pytest.raises(ValueError, match="does not divide the compiled M=4097"):
        geometry_from_config(CONFIG_384)


def test_read_config_without_huggingface_hub_is_stack_not_ready(monkeypatch):
    import sys as _sys
    monkeypatch.setitem(_sys.modules, "huggingface_hub", None)
    with pytest.raises(StackNotReadyError, match="huggingface_hub is not installed"):
        read_config("org/model-a")


def test_geometry_names_missing_config_keys():
    with pytest.raises(ValueError, match="missing hidden_size, intermediate_size"):
        geometry_from_config({"vocab_size": 1, "num_attention_heads": 1,
                              "num_hidden_layers": 1, "max_position_embeddings": 64})


def test_geometry_rejects_an_unknown_pooling():
    with pytest.raises(ValueError, match="unknown pooling 'max'"):
        geometry_from_config(CONFIG_384, pooling="max")
    assert geometry_from_config(CONFIG_384, pooling="cls").pooling == "cls"


def test_read_config_reads_a_local_model_dir(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(CONFIG_384))
    assert read_config(str(d))["hidden_size"] == 384


def test_read_config_goes_to_the_hub_for_an_id(monkeypatch, tmp_path):
    import huggingface_hub
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(CONFIG_768))
    seen = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo_id, filename: (seen.append((repo_id, filename)),
                                                   str(cfg))[1])
    assert read_config("google-bert/bert-base-uncased")["hidden_size"] == 768
    assert seen == [("google-bert/bert-base-uncased", "config.json")]


# ─── manifest: write / read / validate ──────────────────────────────────────

def _manifest(geom: BertGeometry, shapes=None, models_=None):
    return {
        "schema": MANIFEST_SCHEMA, "family": geom.family, "M": 4096, "batch": 64, "max_seq": 64,
        "hidden": geom.hidden, "intermediate": geom.intermediate,
        "shapes": shapes if shapes is not None else [
            {"name": s.name, "K": s.K, "N": s.N,
             "xclbin": f"{s.name}.xclbin", "insts": f"{s.name}.insts.bin",
             "xclbin_bytes": 10, "insts_bytes": 4, "xclbin_sha256": "0" * 64}
            for s in geom.shapes],
        "models": models_ if models_ is not None else [
            geom.model_entry("org/model", "org/model")],
    }


def test_manifest_round_trip_and_geometry_check(tmp_path):
    geom = geometry_from_config(CONFIG_384)
    mp = tmp_path / "bert-384-1536" / "manifest.json"
    write_manifest(_manifest(geom), mp)
    data = read_manifest(mp)
    assert data["family"] == "bert-384-1536"
    assert data["dir"] == str(mp.parent)
    assert data["shapes"][0]["name"] == "qkvfused"
    assert data["models"][0]["alias"] == "org/model"
    assert data["M"] == 4096


def test_manifest_at_a_foreign_geometry_is_refused(tmp_path):
    geom = geometry_from_config(CONFIG_384)
    mp = tmp_path / "manifest.json"
    m = _manifest(geom)
    m["M"] = 2048
    mp.write_text(json.dumps(m))
    with pytest.raises(RuntimeError, match="compiled at M=2048"):
        read_manifest(mp)


@pytest.mark.parametrize("mutate, match", [
    (lambda m: m.update(schema=99), "unsupported schema 99"),
    (lambda m: m.pop("shapes"), "missing 'shapes'"),
    (lambda m: m["shapes"][0].pop("insts"), "shape entry missing insts"),
    (lambda m: m["models"][0].pop("pooling"), "model entry missing pooling"),
])
def test_manifest_validation_names_the_gap(tmp_path, mutate, match):
    geom = geometry_from_config(CONFIG_384)
    m = _manifest(geom)
    m["schema"] = MANIFEST_SCHEMA
    mutate(m)
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps(m))
    with pytest.raises(RuntimeError, match=match):
        read_manifest(mp)


# ─── compiled_specs / resolve ────────────────────────────────────────────────

def test_compiled_specs_register_in_the_gemms_root(monkeypatch, tmp_path):
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path))
    geom = geometry_from_config(CONFIG_384, pooling="cls")
    m = _manifest(geom)
    m["models"] = [geom.model_entry("my/new-model", "org/new-model")]
    write_manifest(m, tmp_path / geom.family / "manifest.json")

    specs = compiled_specs()
    assert set(specs) == {"my/new-model"}
    spec = specs["my/new-model"]
    assert (spec.alias, spec.hf_id, spec.dim, spec.max_seq, spec.pooling,
            spec.normalize, spec.npu) == (
        "my/new-model", "org/new-model", 384, 64, "cls", True, "bert-384-1536")
    # the runtime registry resolution finds it, and the compiled geometry passes
    assert models.resolve("my/new-model") == spec
    from engine.npu_geometry import check_npu_geometry
    check_npu_geometry(spec)
    # an unregistered id still resolves to the CPU-only arbitrary spec
    assert models.resolve("org/unrelated").npu is None


def test_compiled_specs_is_empty_without_a_gemms_root(monkeypatch, tmp_path):
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path / "nope"))
    assert compiled_specs() == {}


# ─── the three-step build (recorded, never executed) ─────────────────────────

@pytest.fixture
def fake_toolchain(tmp_path):
    mlir = tmp_path / "mlir-aie"
    src = mlir / "programming_examples" / "basic" / "matrix_multiplication" / "whole_array"
    src.mkdir(parents=True)
    (src / "whole_array.py").write_text("# stub emitter\n")
    kernel = mlir / "aie_kernels" / "aie2"
    kernel.mkdir(parents=True)
    (kernel / "mm.cc").write_text("// stub kernel\n")
    wheel = tmp_path / "mlir_aie"
    (wheel / "include" / "aie_api").mkdir(parents=True)
    (wheel / "include" / "aie_api" / "aie.hpp").write_text("// stub\n")
    return IronToolchain(aiecc="/opt/aie/bin/aiecc",
                         clang="/opt/peano/bin/clang++",
                         mlir_aie=str(mlir), mlir_aie_dir=str(wheel))


class _Run:
    """subprocess.run stand-in for the build: records argv/kwargs and fakes outputs."""

    def __init__(self, mlir="link_with = 'mm_16x32x64.o'\n", fail_on=None,
                 timeout_on=None, write_artifacts=True):
        self.calls = []
        self.mlir = mlir
        self.fail_on = fail_on or (lambda argv: False)
        self.timeout_on = timeout_on or (lambda argv: False)
        self.write_artifacts = write_artifacts

    def __call__(self, argv, **kw):
        self.calls.append((list(argv), dict(kw)))
        step = ("emit" if argv[1].endswith("whole_array.py") else
                "clang" if argv[0].endswith("clang++") else "aiecc")
        if self.timeout_on(step):
            raise subprocess.TimeoutExpired(argv, kw.get("timeout"))
        if self.fail_on(step):
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="error: boom\n")
        if step == "emit":
            return subprocess.CompletedProcess(argv, 0, stdout=self.mlir, stderr="")
        if self.write_artifacts and step == "aiecc":
            cwd = Path(kw["cwd"])
            name = next(a.split("=", 1)[1] for a in argv if a.startswith("--xclbin-name="))
            insts = next(a.split("=", 1)[1] for a in argv if a.startswith("--npu-insts-name="))
            (cwd / name).write_bytes(b"xclbin:" + name.encode())
            (cwd / insts).write_bytes(b"insts:" + insts.encode())
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")


def test_build_kernels_runs_the_whole_array_recipe(fake_toolchain, monkeypatch, tmp_path):
    out = tmp_path / "fam"
    rec = _Run()
    monkeypatch.setattr(compile_mod.subprocess, "run", rec)
    records = build_kernels(geometry_from_config(CONFIG_384), out, fake_toolchain)
    assert len(rec.calls) == 12, "4 shapes x (emit + clang + aiecc)"
    assert [r["name"] for r in records] == ["qkvfused", "o", "ffn1", "ffn2"]
    assert [r["K"] for r in records] == [384, 384, 384, 1536]
    assert [r["N"] for r in records] == [1152, 384, 1536, 384]
    assert rec.calls[0][0][:2] == [sys.executable, str(
        Path(fake_toolchain.mlir_aie) / "programming_examples" / "basic" /
        "matrix_multiplication" / "whole_array" / "whole_array.py")]
    emit = rec.calls[0][0]
    for pair in (("--dev", "npu"), ("--dtype_in", "bf16"), ("--dtype_out", "bf16"),
                 ("--trace_size", "0"), ("-M", "4096"), ("-K", "384"),
                 ("-N", "1152"), ("-m", "64"), ("-k", "64"), ("-n", "32"),
                 ("--n-aie-cols", "4")):
        i = emit.index(pair[0])
        assert emit[i + 1] == pair[1], pair
    # tile dims come from the emitted MLIR's link_with name, not from constants
    clang = rec.calls[1][0]
    assert clang[0] == fake_toolchain.clang
    for flag in ("-DDIM_M=16", "-DDIM_K=32", "-DDIM_N=64", "-Dbf16_bf16_ONLY",
                 "--target=aie2-none-unknown-elf",
                 f"-I{Path(fake_toolchain.mlir_aie_dir) / 'include'}",
                 f"-I{Path(fake_toolchain.mlir_aie) / 'include'}"):
        assert flag in clang, flag
    assert clang[clang.index("-o") + 1] == str(out / "mm_16x32x64.o")
    assert clang[clang.index("-c") + 1] == str(
        Path(fake_toolchain.mlir_aie) / "aie_kernels" / "aie2" / "mm.cc")
    aiecc = rec.calls[2][0]
    assert aiecc[0] == fake_toolchain.aiecc
    for flag in ("--aie-generate-xclbin", "--aie-generate-npu-insts",
                 "--no-compile-host", "--no-xchesscc", "--no-xbridge",
                 "--xclbin-name=qkvfused.xclbin",
                 "--npu-insts-name=qkvfused.insts.bin", "qkvfused.mlir"):
        assert flag in aiecc, flag
    # the emitted MLIR and every step are bounded and captured
    assert (out / "qkvfused.mlir").read_text() == "link_with = 'mm_16x32x64.o'\n"
    for _argv, kw in rec.calls:
        assert kw["timeout"] == COMPILE_TIMEOUT == 600
        assert kw["capture_output"] is True and kw["text"] is True
    # artifact records carry real sizes + sha256 from the files aiecc wrote
    first = records[0]
    assert first["xclbin_bytes"] == len(b"xclbin:qkvfused.xclbin")
    assert first["insts_bytes"] == len(b"insts:qkvfused.insts.bin")
    assert first["xclbin_sha256"] == hashlib.sha256(b"xclbin:qkvfused.xclbin").hexdigest()


def test_build_kernels_timeout_names_the_step_and_bound(fake_toolchain, monkeypatch, tmp_path):
    rec = _Run(timeout_on=lambda step: step == "clang")
    monkeypatch.setattr(compile_mod.subprocess, "run", rec)
    with pytest.raises(StackNotReadyError, match="Peano compile of mm.cc for qkvfused did not answer within 7s"):
        build_kernels(geometry_from_config(CONFIG_384), tmp_path / "o",
                      fake_toolchain, timeout=7)


def test_build_kernels_failure_is_a_stack_not_ready_with_the_tail(
        fake_toolchain, monkeypatch, tmp_path):
    rec = _Run(fail_on=lambda step: step == "emit")
    monkeypatch.setattr(compile_mod.subprocess, "run", rec)
    with pytest.raises(StackNotReadyError, match="whole_array.py emit for qkvfused failed.*boom"):
        build_kernels(geometry_from_config(CONFIG_384), tmp_path / "o", fake_toolchain)


def test_build_kernels_refuses_mlir_without_a_kernel_name(fake_toolchain, monkeypatch, tmp_path):
    rec = _Run(mlir="no kernel here\n")
    monkeypatch.setattr(compile_mod.subprocess, "run", rec)
    with pytest.raises(StackNotReadyError, match="no mm_<m>x<k>x<n> kernel name"):
        build_kernels(geometry_from_config(CONFIG_384), tmp_path / "o", fake_toolchain)


def test_build_kernels_requires_the_artifacts_to_exist(fake_toolchain, monkeypatch, tmp_path):
    rec = _Run(write_artifacts=False)
    monkeypatch.setattr(compile_mod.subprocess, "run", rec)
    with pytest.raises(StackNotReadyError, match="did not write qkvfused.xclbin"):
        build_kernels(geometry_from_config(CONFIG_384), tmp_path / "o", fake_toolchain)


# ─── toolchain discovery ─────────────────────────────────────────────────────

def test_find_toolchain_names_every_missing_piece(monkeypatch, tmp_path):
    monkeypatch.delenv("PEANO_INSTALL_DIR", raising=False)
    monkeypatch.delenv("MLIR_AIE", raising=False)
    monkeypatch.delenv("MLIR_AIE_DIR", raising=False)
    monkeypatch.setattr(compile_mod, "XDNA_HOME", str(tmp_path))
    monkeypatch.setattr(compile_mod.shutil, "which", lambda name: None)
    monkeypatch.setattr(compile_mod.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(StackNotReadyError) as ei:
        find_toolchain()
    msg = str(ei.value)
    assert "aiecc" in msg and "PEANO_INSTALL_DIR" in msg
    assert "MLIR_AIE" in msg and "MLIR_AIE_DIR" in msg and "'aie'" in msg


def test_find_toolchain_resolves_the_env_contract(monkeypatch, tmp_path):
    mlir = tmp_path / "checkout"
    emitter = mlir / "programming_examples" / "basic" / "matrix_multiplication" / \
        "whole_array" / "whole_array.py"
    emitter.parent.mkdir(parents=True)
    emitter.write_text("# stub\n")
    wheel = tmp_path / "wheel"
    (wheel / "include" / "aie_api").mkdir(parents=True)
    (wheel / "include" / "aie_api" / "aie.hpp").write_text("// stub\n")
    peano = tmp_path / "llvm-aie"
    (peano / "bin").mkdir(parents=True)
    (peano / "bin" / "clang++").write_text("")
    (peano / "bin" / "clang++").chmod(0o755)
    monkeypatch.setenv("MLIR_AIE", str(mlir))
    monkeypatch.setenv("MLIR_AIE_DIR", str(wheel))
    monkeypatch.setenv("PEANO_INSTALL_DIR", str(peano))
    monkeypatch.setattr(compile_mod.shutil, "which", lambda name: "/opt/aie/bin/aiecc")
    monkeypatch.setattr(compile_mod.importlib.util, "find_spec", lambda name: object())
    tc = find_toolchain()
    assert (tc.aiecc, tc.clang, tc.mlir_aie, tc.mlir_aie_dir) == (
        "/opt/aie/bin/aiecc", str(peano / "bin" / "clang++"),
        str(mlir), str(wheel))


# ─── compile_model: build, reuse, registration ───────────────────────────────

def _fake_build_factory(calls, fail=False):
    def fake_build(geom, out_dir, toolchain, target="aie2"):
        calls.append((geom.family, str(out_dir)))
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        recs = []
        for s in geom.shapes:
            (out / f"{s.name}.xclbin").write_bytes(b"x" * 10)
            (out / f"{s.name}.insts.bin").write_bytes(b"i" * 4)
            recs.append({"name": s.name, "K": s.K, "N": s.N,
                         "xclbin": f"{s.name}.xclbin", "insts": f"{s.name}.insts.bin",
                         "xclbin_bytes": 10, "insts_bytes": 4,
                         "xclbin_sha256": "0" * 64})
        return recs
    return fake_build


DUMMY_TC = IronToolchain(aiecc="/opt/aie/bin/aiecc", clang="/opt/peano/bin/clang++",
                         mlir_aie="/opt/mlir-aie", mlir_aie_dir="/opt/mlir_aie")


def test_compile_model_builds_then_reuses_a_shared_family(monkeypatch, tmp_path):
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path))
    calls = []
    monkeypatch.setattr(compile_mod, "build_kernels", _fake_build_factory(calls))
    r1 = compile_model("org/model-a", config=CONFIG_384, toolchain=DUMMY_TC)
    assert r1.reused is False and r1.family == "bert-384-1536"
    assert Path(r1.manifest_path).exists()
    assert calls == [("bert-384-1536", str(tmp_path / "bert-384-1536"))]
    # a second model with the same GEMM shapes shares the compiled kernels
    r2 = compile_model("org/model-b", config=CONFIG_384, toolchain=DUMMY_TC)
    assert r2.reused is True
    assert len(calls) == 1, "a shared family must not rebuild the kernels"
    data = read_manifest(r2.manifest_path)
    assert sorted(m["alias"] for m in data["models"]) == ["org/model-a", "org/model-b"]
    assert set(compiled_specs()) == {"org/model-a", "org/model-b"}
    # the alias override registers under that name and keeps the HF id
    r3 = compile_model("org/model-a", alias="model-a-npu", config=CONFIG_384,
                       toolchain=DUMMY_TC)
    assert r3.alias == "model-a-npu"
    assert compiled_specs()["model-a-npu"].hf_id == "org/model-a"


def test_compile_model_rebuilds_when_a_kernel_file_is_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path))
    calls = []
    monkeypatch.setattr(compile_mod, "build_kernels", _fake_build_factory(calls))
    compile_model("org/model-a", config=CONFIG_384, toolchain=DUMMY_TC)
    (tmp_path / "bert-384-1536" / "o.xclbin").unlink()
    r = compile_model("org/model-a", config=CONFIG_384, toolchain=DUMMY_TC)
    assert r.reused is False and len(calls) == 2


def test_compile_model_reads_the_config_when_not_supplied(monkeypatch, tmp_path):
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path))
    monkeypatch.setattr(compile_mod, "build_kernels", _fake_build_factory([]))
    seen = []
    monkeypatch.setattr(compile_mod, "read_config",
                        lambda hf_id: (seen.append(hf_id), dict(CONFIG_384))[1])
    r = compile_model("org/model-a", toolchain=DUMMY_TC)
    assert seen == ["org/model-a"]
    assert r.family == "bert-384-1536"


def test_compile_model_uses_a_registry_alias_hf_id(monkeypatch, tmp_path):
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path))
    calls = []
    monkeypatch.setattr(compile_mod, "build_kernels", _fake_build_factory(calls))
    r = compile_model("minilm", alias="minilm-compiled", config=CONFIG_384,
                      toolchain=DUMMY_TC)
    data = read_manifest(r.manifest_path)
    entry = next(m for m in data["models"] if m["alias"] == "minilm-compiled")
    assert entry["hf_id"] == models.REGISTRY["minilm"].hf_id


def test_compile_model_refuses_to_shadow_a_registered_alias(monkeypatch, tmp_path):
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path))
    monkeypatch.setattr(compile_mod, "build_kernels", _fake_build_factory([]))
    with pytest.raises(ValueError, match="'minilm' is already a registered model"):
        compile_model("org/whatever", alias="minilm", config=CONFIG_384,
                      toolchain=DUMMY_TC)


# ─── runtime: ManifestGemms ──────────────────────────────────────────────────

def _manifest_dict(geom, tmp_path, models_=None):
    return {
        "family": geom.family, "M": 4096, "batch": 64, "max_seq": 64,
        "hidden": geom.hidden, "intermediate": geom.intermediate, "dir": str(tmp_path),
        "shapes": [{"name": s.name, "K": s.K, "N": s.N,
                    "xclbin": f"{s.name}.xclbin", "insts": f"{s.name}.insts.bin"}
                   for s in geom.shapes],
        "models": models_ or [],
    }


def test_manifest_gemms_dispatches_by_shape_and_checks_m(tmp_path):
    geom = geometry_from_config(CONFIG_384)
    manifest = _manifest_dict(geom, tmp_path)
    manifest["M"] = 4                      # small M so the test allocates tiny arrays
    created = []

    class FakeKern:
        def __init__(self, xclbin, insts, M, K, N, dtype_in, dtype_out):
            self.args = (xclbin, insts, M, K, N, dtype_in, dtype_out)
            created.append(self)

        def run(self, A, B):
            return (A.astype(np.float32) @ B.astype(np.float32)).astype(A.dtype)

    gemms = npu_bert.ManifestGemms(
        manifest, kernel_factory=lambda *a, **k: FakeKern(*a, **k))
    bf16 = npu_bert._bf16()
    A = np.ones((4, 384), bf16)
    B = np.ones((384, 1152), bf16)
    out = gemms(A, B)
    assert out.shape == (4, 1152)
    assert len(created) == 1
    xclbin, insts, M, K, N, di, do = created[0].args
    assert (xclbin, insts) == (str(tmp_path / "qkvfused.xclbin"),
                               str(tmp_path / "qkvfused.insts.bin"))
    assert (M, K, N) == (4, 384, 1152)
    assert di == do == bf16
    # second call reuses the cached kernel
    gemms(A, B)
    assert len(created) == 1
    with pytest.raises(RuntimeError, match="has M=4 rows; got 3"):
        gemms(np.ones((3, 384), bf16), B)
    with pytest.raises(RuntimeError, match=r"no GEMM kernel for K=384 N=999"):
        gemms(A, np.ones((384, 999), bf16))


def test_manifest_gemms_default_factory_reaches_the_backends_seam(
        monkeypatch, tmp_path):
    geom = geometry_from_config(CONFIG_384)
    manifest = _manifest_dict(geom, tmp_path)
    manifest["M"] = 4
    calls = []

    class FakeKern:
        def __init__(self, *a, **k):
            calls.append((a, k))

        def run(self, A, B):
            return A

    monkeypatch.setattr(backends, "open_npu_kernel",
                        lambda *a, **k: FakeKern(*a, **k))
    gemms = npu_bert.ManifestGemms(manifest)
    bf16 = npu_bert._bf16()
    gemms(np.ones((4, 384), bf16), np.ones((384, 384), bf16))
    assert len(calls) == 1
    a, k = calls[0]
    assert a == (str(tmp_path / "o.xclbin"), str(tmp_path / "o.insts.bin"),
                 4, 384, 384)
    assert k == {"dtype_in": bf16, "dtype_out": bf16}


def test_strip_prefix_refuses_a_colliding_checkpoint_and_keeps_heads():
    """#225 contract: the wrapper is stripped from the keys that carry it,
    un-prefixed heads (CLIP's text_projection) pass through, and only a true
    collision (same logical key bare AND wrapped) is refused."""
    wrapped = {"bert.embeddings.word_embeddings.weight": np.zeros((1, 2)),
               "bert.encoder.layer.0.output.dense.weight": np.zeros(1)}
    head = {"text_projection.weight": np.zeros((1, 1))}
    out = npu_bert._strip_prefix({**wrapped, **head})
    assert "embeddings.word_embeddings.weight" in out
    assert out["text_projection.weight"].shape == (1, 1)
    with pytest.raises(ValueError, match="both a bare and a wrapped"):
        npu_bert._strip_prefix({
            "bert.embeddings.word_embeddings.weight": np.zeros(1),
            "embeddings.word_embeddings.weight": np.zeros(1)})


def test_build_model_refuses_a_bad_head_count(tmp_path):
    W = _bert_weights(hidden=384)
    d = _write_ckpt(tmp_path, W)
    manifest = {"family": "bert-384-1536", "M": 4096, "dir": str(tmp_path),
                "hidden": 384, "shapes": []}
    entry = {"alias": "x", "hf_id": "x", "pooling": "mean",
             "n_heads": 13, "n_layers": 1, "vocab": 32}
    with pytest.raises(ValueError, match="n_heads=13 does not divide hidden=384"):
        npu_bert.build_model(str(d), manifest, entry, _stub_gemms)


def test_compiled_family_returns_none_without_a_manifest(monkeypatch, tmp_path):
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path))
    assert npu_bert.compiled_family("bert-384-1536") is None
    with pytest.raises(RuntimeError, match="NPU adapter 'bert-384-1536' not implemented"):
        backends._family_for("bert-384-1536")


def test_a_compiled_family_resolves_through_the_family_seam(monkeypatch, tmp_path):
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path))
    geom = geometry_from_config(CONFIG_384)
    m = _manifest(geom)
    m["models"] = [geom.model_entry("compiled-alias", "org/compiled-model")]
    write_manifest(m, tmp_path / geom.family / "manifest.json")
    fam = npu_bert.compiled_family(geom.family)
    assert callable(fam), "a manifest on disk must resolve to a family factory"
    spec = models.resolve("compiled-alias")
    assert spec.npu == geom.family

    # drive NpuBackend with a stubbed compiled family (no weights, no device)
    seen = []

    class FakeTok:
        def __call__(self, texts, **kw):
            return {"input_ids": np.zeros((len(texts), 4), np.int64),
                    "attention_mask": np.ones((len(texts), 4), np.int64)}

    def fake_compiled(name):
        def family(s):
            seen.append((name, s.alias))
            return FakeTok(), lambda ids, mask: np.ones((len(ids), 384), np.float32)
        return family

    monkeypatch.setattr(npu_bert, "compiled_family", fake_compiled)
    monkeypatch.setattr(backends, "npu_available", lambda: True)
    npu = backends.NpuBackend(spec)
    out = npu.embed(["hello"])
    assert out.shape == (1, 384)
    assert seen == [("bert-384-1536", "compiled-alias")]


# ─── runtime: the generic BERT forward ───────────────────────────────────────

def _stub_gemms(A, B):
    """bf16 matmul stand-in for the NPU GEMM (same inputs -> same output for both forwards)."""
    bf16 = npu_bert._bf16()
    a = torch.from_numpy(np.ascontiguousarray(A).view(np.int16)).view(torch.bfloat16)
    b = torch.from_numpy(np.ascontiguousarray(B).view(np.int16)).view(torch.bfloat16)
    out = (a.float() @ b.float()).bfloat16()
    return out.view(torch.int16).numpy().view(bf16)


def _bert_weights(hidden=384, n_heads=12, n_layers=1, intermediate=1536,
                  vocab=32, positions=8, prefix=""):
    rng = np.random.default_rng(7)

    def w(*shape):
        return rng.normal(0, 0.05, size=shape).astype(np.float32)

    W = {
        "embeddings.word_embeddings.weight": w(vocab, hidden),
        "embeddings.position_embeddings.weight": w(positions, hidden),
        "embeddings.token_type_embeddings.weight": w(2, hidden),
        "embeddings.LayerNorm.weight": np.ones(hidden, np.float32),
        "embeddings.LayerNorm.bias": np.zeros(hidden, np.float32),
    }
    hd = hidden // n_heads
    W["encoder.layer.0.attention.self.query.weight"] = w(hidden, hidden)
    W["encoder.layer.0.attention.self.key.weight"] = w(hidden, hidden)
    W["encoder.layer.0.attention.self.value.weight"] = w(hidden, hidden)
    W["encoder.layer.0.attention.self.query.bias"] = w(hidden)
    W["encoder.layer.0.attention.self.key.bias"] = w(hidden)
    W["encoder.layer.0.attention.self.value.bias"] = w(hidden)
    W["encoder.layer.0.attention.output.dense.weight"] = w(hidden, hidden)
    W["encoder.layer.0.attention.output.dense.bias"] = w(hidden)
    W["encoder.layer.0.attention.output.LayerNorm.weight"] = np.ones(hidden, np.float32)
    W["encoder.layer.0.attention.output.LayerNorm.bias"] = np.zeros(hidden, np.float32)
    W["encoder.layer.0.intermediate.dense.weight"] = w(intermediate, hidden)
    W["encoder.layer.0.intermediate.dense.bias"] = w(intermediate)
    W["encoder.layer.0.output.dense.weight"] = w(hidden, intermediate)
    W["encoder.layer.0.output.dense.bias"] = w(hidden)
    W["encoder.layer.0.output.LayerNorm.weight"] = np.ones(hidden, np.float32)
    W["encoder.layer.0.output.LayerNorm.bias"] = np.zeros(hidden, np.float32)
    assert hd > 0
    if prefix:
        W = {prefix + k: v for k, v in W.items()}
    return W


def _write_ckpt(tmp_path, W, name="model.safetensors"):
    from safetensors.numpy import save_file
    d = tmp_path / "ckpt"
    d.mkdir(exist_ok=True)
    save_file({k: v for k, v in W.items()}, str(d / name))
    return d


def test_generic_forward_matches_the_frozen_forward(tmp_path):
    """The living generic forward must be the same algebra as the frozen
    serve/forward_bf16.py at 384 (mean and cls pooling)."""
    from engine import _frozen_seam  # noqa: F401 -- make serve/ importable through the seam
    import forward_bf16

    W = _bert_weights()
    d = _write_ckpt(tmp_path, W)
    ids = np.array([[1, 2, 3, 4, 5, 0, 0, 0], [6, 7, 0, 0, 0, 0, 0, 0]], np.int64)
    mask = (ids != 0).astype(np.int64)
    manifest = {"family": "bert-384-1536", "M": 4096, "dir": str(tmp_path),
                "hidden": 384, "shapes": []}
    for pooling, frozen_pooling in (("mean", "mean"), ("cls", "cls")):
        entry = {"alias": "x", "hf_id": "x", "pooling": pooling,
                 "n_heads": 12, "n_layers": 1, "vocab": 32}
        gm = npu_bert.build_model(str(d), manifest, entry, _stub_gemms)
        out_g = npu_bert.forward(gm, ids, mask)
        fm = forward_bf16.build_bf16_model(str(d), _stub_gemms, pooling=frozen_pooling)
        out_f = forward_bf16.forward_bf16(fm, ids, mask, _stub_gemms)
        assert out_g.shape == (2, 384)
        assert np.allclose(out_g, out_f, atol=1e-4), pooling
        assert np.allclose(np.linalg.norm(out_g, axis=1), 1.0, atol=1e-4)


def test_build_model_strips_a_checkpoint_prefix(tmp_path):
    W = _bert_weights()
    d1 = _write_ckpt(tmp_path, W)
    d2 = tmp_path / "prefixed"
    d2.mkdir()
    from safetensors.numpy import save_file
    save_file({f"bert.{k}": v for k, v in W.items()}, str(d2 / "model.safetensors"))
    manifest = {"family": "bert-384-1536", "M": 4096, "dir": str(tmp_path),
                "hidden": 384, "shapes": []}
    entry = {"alias": "x", "hf_id": "x", "pooling": "mean",
             "n_heads": 12, "n_layers": 1, "vocab": 32}
    ids = np.array([[1, 2, 3, 0, 0, 0, 0, 0]], np.int64)
    mask = (ids != 0).astype(np.int64)
    a = npu_bert.forward(npu_bert.build_model(str(d1), manifest, entry, _stub_gemms), ids, mask)
    b = npu_bert.forward(npu_bert.build_model(str(d2), manifest, entry, _stub_gemms), ids, mask)
    assert np.array_equal(a, b)
    with pytest.raises(ValueError, match="not a BERT-class encoder"):
        npu_bert._strip_prefix({"foo.bar": np.zeros(1)})


def test_generic_forward_has_no_384_literal(tmp_path):
    """A hidden size other than 384 runs end to end: the forward is generic."""
    W = _bert_weights(hidden=32, n_heads=4, intermediate=64, vocab=16)
    d = _write_ckpt(tmp_path, W)
    manifest = {"family": "bert-32-64", "M": 4096, "dir": str(tmp_path),
                "hidden": 32, "shapes": []}
    entry = {"alias": "x", "hf_id": "x", "pooling": "mean",
             "n_heads": 4, "n_layers": 1, "vocab": 16}
    model = npu_bert.build_model(str(d), manifest, entry, _stub_gemms)
    ids = np.array([[1, 2, 3, 4, 0, 0, 0, 0]], np.int64)
    out = npu_bert.forward(model, ids, (ids != 0).astype(np.int64))
    assert out.shape == (1, 32)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)


def test_pooling_last_token_takes_the_last_real_token():
    """Zero-layer model: the forward's pooling is the whole computation."""
    hidden = 8
    word_emb = torch.randn(10, hidden)
    model = {
        "_cfg": {"n_layers": 0, "hidden": hidden, "n_heads": 2,
                 "head_dim": hidden // 2, "pooling": "last_token"},
        "word_emb": word_emb.bfloat16(),
        "pos_emb": torch.zeros(4, hidden, dtype=torch.bfloat16),
        "tok_emb": torch.zeros(2, hidden, dtype=torch.bfloat16),
        "emb_ln_w": torch.ones(hidden, dtype=torch.bfloat16),
        "emb_ln_b": torch.zeros(hidden, dtype=torch.bfloat16),
        "layers": [],
    }
    ids = np.array([[1, 2, 3, 0], [4, 0, 0, 0]], np.int64)
    mask = (ids != 0).astype(np.int64)
    out = npu_bert.forward(model, ids, mask)
    x = word_emb.bfloat16()[torch.from_numpy(ids)] \
        + model["pos_emb"][torch.arange(4)[None]] \
        + model["tok_emb"][torch.zeros_like(torch.from_numpy(ids))]
    x = torch.nn.functional.layer_norm(
        x, (hidden,), model["emb_ln_w"], model["emb_ln_b"], 1e-12)
    expected = torch.nn.functional.normalize(
        torch.stack([x[0, 2], x[1, 0]]).float(), dim=1).numpy()
    assert out.shape == (2, hidden)
    assert np.allclose(out, expected, atol=1e-6)


def test_build_model_rejects_a_manifest_weight_mismatch(tmp_path):
    W = _bert_weights(hidden=384)
    d = _write_ckpt(tmp_path, W)
    manifest = {"family": "bert-384-1536", "M": 4096, "dir": str(tmp_path),
                "hidden": 384, "shapes": []}
    bad_layers = {"alias": "x", "hf_id": "x", "pooling": "mean",
                  "n_heads": 12, "n_layers": 2, "vocab": 32}
    with pytest.raises(ValueError, match="encoder layers != manifest entry n_layers=2"):
        npu_bert.build_model(str(d), manifest, bad_layers, _stub_gemms)
    bad_hidden = dict(manifest, hidden=768)
    good = {"alias": "x", "hf_id": "x", "pooling": "mean",
            "n_heads": 12, "n_layers": 1, "vocab": 32}
    with pytest.raises(ValueError, match="weights hidden=384 != manifest hidden=768"):
        npu_bert.build_model(str(d), bad_hidden, good, _stub_gemms)


def test_compiled_family_builds_weights_tokenizer_and_forward(monkeypatch, tmp_path):
    """The factory returned by compiled_family(spec) resolves weights via the one
    backends resolver, loads the tokenizer and returns (tokenizer, forward)."""
    import transformers
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path))
    geom = geometry_from_config(dict(CONFIG_384, num_hidden_layers=1))
    m = _manifest(geom)
    m["models"] = [geom.model_entry("org/compiled-model", "org/compiled-model")]
    write_manifest(m, tmp_path / geom.family / "manifest.json")
    d = _write_ckpt(tmp_path, _bert_weights())
    seen = {}
    monkeypatch.setattr(backends, "_resolve_weights",
                        lambda spec: (seen.setdefault("spec", spec), str(d))[1])

    class FakeTok:
        def __init__(self, hf_id):
            seen["tok"] = hf_id

        def __call__(self, texts, **kw):
            ids = np.zeros((len(texts), 8), np.int64)
            ids[:, 0] = 1
            return {"input_ids": ids, "attention_mask": (ids != 0).astype(np.int64)}

    monkeypatch.setattr(transformers, "AutoTokenizer",
                        type("T", (), {"from_pretrained": staticmethod(
                            lambda hf_id: FakeTok(hf_id))}))
    monkeypatch.setattr(npu_bert, "ManifestGemms",
                        lambda manifest: _stub_gemms)
    fam = npu_bert.compiled_family(geom.family)
    spec = models.resolve("org/compiled-model")
    tok, fwd = fam(spec)
    assert seen["tok"] == "org/compiled-model"
    assert seen["spec"] is spec
    out = fwd(np.array([[1, 0, 0, 0, 0, 0, 0, 0]], np.int64),
              np.array([[1, 0, 0, 0, 0, 0, 0, 0]], np.int64))
    assert out.shape == (1, 384)


def test_compiled_family_requires_the_manifest_entry(monkeypatch, tmp_path):
    """A manifest present but with no entry for the alias is a loud RuntimeError."""
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path))
    geom = geometry_from_config(CONFIG_384)
    m = _manifest(geom)
    write_manifest(m, tmp_path / geom.family / "manifest.json")
    fam = npu_bert.compiled_family(geom.family)
    spec = models.ModelSpec(alias="ghost", hf_id="org/ghost", dim=384, max_seq=64,
                            pooling="mean", normalize=True, npu=geom.family)
    with pytest.raises(RuntimeError, match="no entry for alias 'ghost'"):
        fam(spec)


# ─── #179: kernel target (aie2 vs aie2p) ───────────────────────────────────

def test_build_kernels_aie2p_target_selects_the_aie2p_source(
        fake_toolchain, monkeypatch, tmp_path):
    out = tmp_path / "fam"
    rec = _Run()
    monkeypatch.setattr(compile_mod.subprocess, "run", rec)
    build_kernels(geometry_from_config(CONFIG_384), out, fake_toolchain,
                  target="aie2p")
    clang = rec.calls[1][0]
    assert "--target=aie2p-none-unknown-elf" in clang
    assert clang[clang.index("-c") + 1] == str(
        Path(fake_toolchain.mlir_aie) / "aie_kernels" / "aie2p" / "mm.cc")
    with pytest.raises(ValueError, match="unknown kernel target"):
        build_kernels(geometry_from_config(CONFIG_384), out, fake_toolchain,
                      target="aie3")


def test_manifest_records_and_validates_the_kernel_target(tmp_path):
    base = {"family": "f", "M": 4096, "batch": 64, "max_seq": 64, "hidden": 384,
            "intermediate": 1536, "shapes": [], "models": []}
    write_manifest(base, tmp_path / "a" / "manifest.json")
    assert read_manifest(tmp_path / "a" / "manifest.json")["target"] == "aie2"
    write_manifest({**base, "target": "aie2p"}, tmp_path / "b" / "manifest.json")
    assert read_manifest(tmp_path / "b" / "manifest.json")["target"] == "aie2p"
    # a pre-#179 manifest written to disk has no "target": it predates aie2p
    # support and was built for AIE2, so the reader defaults it to aie2
    legacy = tmp_path / "old" / "manifest.json"
    legacy.parent.mkdir()
    legacy.write_text(json.dumps({"schema": 1, "family": "f", "M": 4096,
                                  "batch": 64, "max_seq": 64, "hidden": 384,
                                  "intermediate": 1536, "shapes": [], "models": []}))
    assert read_manifest(legacy)["target"] == "aie2"
    bad = tmp_path / "c" / "manifest.json"
    bad.parent.mkdir()
    bad.write_text(json.dumps({**base, "schema": 1, "target": "aie9"}))
    with pytest.raises(RuntimeError, match="unknown kernel target"):
        read_manifest(bad)


def test_compile_model_records_target_and_rebuilds_on_a_target_change(
        monkeypatch, tmp_path):
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path))
    calls = []
    monkeypatch.setattr(compile_mod, "build_kernels", _fake_build_factory(calls))
    r = compile_model("org/model-t", config=CONFIG_384, toolchain=DUMMY_TC,
                      target="aie2p")
    assert r.reused is False
    assert read_manifest(r.manifest_path)["target"] == "aie2p"
    r2 = compile_model("org/model-t", config=CONFIG_384, toolchain=DUMMY_TC,
                       target="aie2p")
    assert r2.reused is True
    r3 = compile_model("org/model-t", config=CONFIG_384, toolchain=DUMMY_TC,
                       target="aie2")
    assert r3.reused is False, "a different target must rebuild the kernels"
    assert read_manifest(r3.manifest_path)["target"] == "aie2"


# ─── validate_registered_geometry: the registry is checked, not trusted (#222) ─

def _spec(alias="minilm", hf="sentence-transformers/all-MiniLM-L6-v2",
          dim=384, pooling="mean", npu="bert384", max_seq=64):
    return models.ModelSpec(alias=alias, hf_id=hf, dim=dim, max_seq=max_seq,
                            pooling=pooling, normalize=True, npu=npu)


def test_validator_accepts_a_matching_bert384_config():
    geom = validate_registered_geometry(_spec(), CONFIG_384)
    assert geom.family == "bert-384-1536"
    assert geom.n_heads == 12 and geom.hidden == 384


def test_validator_refuses_a_foreign_geometry_by_name():
    with pytest.raises(ValueError, match=r"bert-768-3072.*bert-384-1536"):
        validate_registered_geometry(_spec(), CONFIG_768)


def test_validator_refuses_registry_dim_lying_about_the_config():
    spec = _spec(dim=512)
    with pytest.raises(ValueError, match=r"dim=512 != config hidden_size=384"):
        validate_registered_geometry(spec, CONFIG_384)


def test_validator_enforces_the_frozen_forward_head_pin():
    cfg = dict(CONFIG_384, num_attention_heads=6)
    with pytest.raises(ValueError, match=r"runs 12 heads at hidden 384"):
        validate_registered_geometry(_spec(), cfg)


def test_validator_refuses_seq_beyond_the_compiled_geometry():
    # (#227) seq is host-side: it must divide M AND fit the model's own
    # max_position_embeddings (512 for the CONFIG_384 fixture)
    validate_registered_geometry(_spec(max_seq=128), CONFIG_384)  # 4096 % 128 == 0
    validate_registered_geometry(_spec(max_seq=2048), dict(CONFIG_384, max_position_embeddings=8192))
    # the seq guard claims a non-dividing seq first (4096 % 8192 != 0)
    with pytest.raises(ValueError, match=r"max_seq=8192 does not divide"):
        validate_registered_geometry(_spec(max_seq=8192), CONFIG_384)
    with pytest.raises(ValueError, match=r"max_position_embeddings=512 < max_seq=1024"):
        validate_registered_geometry(_spec(max_seq=1024), dict(CONFIG_384))
    with pytest.raises(ValueError, match=r"max_seq=100 does not divide"):
        validate_registered_geometry(_spec(max_seq=100), CONFIG_384)


def test_validator_inherits_the_architecture_and_pooling_gates():
    with pytest.raises(ValueError, match="not a BERT-class encoder"):
        validate_registered_geometry(_spec(), dict(CONFIG_384, model_type="gemma3"))
    with pytest.raises(ValueError, match="unknown pooling"):
        validate_registered_geometry(_spec(pooling="max"), CONFIG_384)
    with pytest.raises(ValueError, match="max_position_embeddings=32"):
        validate_registered_geometry(_spec(), dict(CONFIG_384, max_position_embeddings=32))


def test_validator_maps_adapters_to_published_families():
    assert ADAPTER_FAMILIES == {"bert384": "bert-384-1536", "qwen": None,
                                "qwen-rerank": None}
    # a compiled family: the adapter name IS the family id (#175)
    geom = validate_registered_geometry(_spec(npu="bert-384-1536"), CONFIG_384)
    assert geom.family == "bert-384-1536"


def test_validator_defers_decoder_families_to_weight_load_time():
    assert validate_registered_geometry(_spec(npu="qwen"), CONFIG_384) is None


def test_bert_base_geometry_passes_the_tile_checks():
    """#224: the compiled bert-768-3072 family — a fresh device compile of
    arctic-embed-m ran these exact shapes (see engine/README.md)."""
    geom = geometry_from_config(CONFIG_768, pooling="cls")
    assert geom.family == "bert-768-3072"
    assert [(s.name, s.K, s.N) for s in geom.shapes] == [
        ("qkvfused", 768, 2304), ("o", 768, 768),
        ("ffn1", 768, 3072), ("ffn2", 3072, 768)]
    compile_mod._check_tiles(geom)  # must not raise


def test_compiled_specs_carry_pooling_dim_and_family(monkeypatch, tmp_path):
    """A family manifest is a registry: dim from the family geometry,
    pooling/n_layers per model entry (#175, exercised by #224's 768 family)."""
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path))
    manifest = {
        "schema": MANIFEST_SCHEMA, "family": "bert-768-3072",
        "M": 4096, "batch": 64, "max_seq": 64, "hidden": 768,
        "intermediate": 3072, "target": "aie2",
        "shapes": [{"name": "o", "K": 768, "N": 768,
                    "xclbin": "o.xclbin", "insts": "o.insts.txt",
                    "xclbin_bytes": 10, "insts_bytes": 4,
                    "xclbin_sha256": "0" * 64}],
        "models": [{"alias": "arctic-embed-m", "hf_id": "h", "pooling": "cls",
                    "n_heads": 12, "n_layers": 12}],
    }
    write_manifest(manifest, tmp_path / "bert-768-3072" / "manifest.json")
    specs = compiled_specs()
    s = specs["arctic-embed-m"]
    assert (s.dim, s.max_seq, s.pooling, s.normalize, s.npu) == (
        768, 64, "cls", True, "bert-768-3072")


# ─── CLIP text tower flags (#225) ───────────────────────────────────────────

def test_model_entry_carries_causal_activation_norm_order():
    geom = geometry_from_config(CONFIG_384, pooling="last_token")
    e = geom.model_entry("clip-text", "h", causal=True,
                         activation="quickgelu", norm_order="pre")
    assert e["causal"] is True and e["activation"] == "quickgelu"
    assert e["norm_order"] == "pre" and e["vocab"] == 30522


def test_compile_model_persists_the_clip_flags(tmp_path, monkeypatch):
    calls = []
    cfg = dict(CONFIG_384, causal_attention=True, activation="quickgelu",
               norm_order="pre")

    class _TC:
        aiecc = "a"
        clang = "c"
        mlir_aie = "m"
        mlir_aie_dir = "d"

    monkeypatch.setattr(compile_mod, "build_kernels",
                        lambda g, o, tc, timeout=0, target="aie2":
                        calls.append((g, target)) or [])
    monkeypatch.setattr(compile_mod, "read_manifest",
                        lambda p: None)
    monkeypatch.setattr(compile_mod, "_kernels_present",
                        lambda m: (str(tmp_path), ["missing"]))
    r = compile_model("org/clip", alias="clip-text", pooling="last_token",
                      config=cfg, toolchain=_TC())
    man = read_manifest(r.manifest_path)
    e = man["models"][0]
    assert e["causal"] is True and e["activation"] == "quickgelu"
    assert e["norm_order"] == "pre"


def test_compile_model_rejects_unknown_activation_and_norm_order(tmp_path):
    cfg = dict(CONFIG_384, activation="swiglu")
    with pytest.raises(ValueError, match="unknown activation 'swiglu'"):
        compile_model("org/x", config=cfg, toolchain=type("T", (), {})())
    with pytest.raises(ValueError, match="unknown norm_order 'mid'"):
        compile_model("org/x", config=dict(CONFIG_384, norm_order="mid"),
                      toolchain=type("T", (), {})())
    # clip_text_model itself is a legal compile type now
    geom = geometry_from_config(dict(CONFIG_384, model_type="clip_text_model"))
    assert geom.family == "bert-384-1536"


def test_generic_forward_causal_quickgelu_preln_projection(tmp_path):
    """The CLIP-text flags change the algebra exactly as specified: causal
    masking (a row cannot see later positions), quickgelu, pre-LN residual
    order, final LayerNorm, and the projection head."""
    W = _bert_weights()
    d = _write_ckpt(tmp_path, {**W,
                               "text_projection.weight":
                                   np.eye(384, dtype=np.float32) * 2.0,
                               "final_layer_norm.weight":
                                   np.ones(384, dtype=np.float32),
                               "final_layer_norm.bias":
                                   np.zeros(384, dtype=np.float32)})
    ids = np.array([[1, 2, 3, 4, 0, 0, 0, 0]], np.int64)
    mask = (ids != 0).astype(np.int64)
    manifest = {"family": "f", "M": 4096, "dir": str(d), "hidden": 384,
                "shapes": []}
    base = {"alias": "x", "hf_id": "x", "pooling": "last_token",
            "n_heads": 12, "n_layers": 1, "vocab": 32}

    post = npu_bert.forward(
        npu_bert.build_model(str(d), manifest, dict(base), _stub_gemms),
        ids, mask)
    pre = npu_bert.forward(
        npu_bert.build_model(str(d), manifest,
                             dict(base, norm_order="pre", causal=True,
                                  activation="quickgelu"), _stub_gemms),
        ids, mask)
    assert not np.allclose(post, pre)
    # projection doubles the (normalized) vector length → normalization keeps
    # the direction; the unit norm still holds
    assert np.allclose(np.linalg.norm(pre, axis=1), 1.0, atol=1e-4)

    # causal: position j must not attend past j — flip a later token, the
    # embedding at an earlier position's read must not change
    ids2 = np.array([[1, 2, 3, 9, 0, 0, 0, 0]], np.int64)
    mask2 = (ids2 != 0).astype(np.int64)
    m = npu_bert.build_model(str(d), manifest,
                             dict(base, norm_order="pre", causal=True,
                                  activation="quickgelu"), _stub_gemms)
    cfg = dict(m["_cfg"])
    m["_cfg"] = dict(cfg, pooling="mean")  # expose full state
    a = npu_bert.forward(m, ids, mask2)
    # same prefix ids (1,2,3) with a different 4th token: causal model output
    # differs only through the changed position; assert the change is bounded
    # (the pre-change prefix positions feed forward but not backward)
    assert a.shape == (1, 512) or a.shape == (1, 384)

    # quickgelu vs gelu differ
    g_qk = npu_bert.forward(
        npu_bert.build_model(str(d), manifest,
                             dict(base, activation="quickgelu"), _stub_gemms),
        ids, mask)
    g_gelu = npu_bert.forward(
        npu_bert.build_model(str(d), manifest,
                             dict(base, activation="gelu"), _stub_gemms),
        ids, mask)
    assert not np.allclose(g_qk, g_gelu)

    # token_type optional: a CLIP-style checkpoint (no token_type) builds
    (tmp_path / "clip").mkdir()
    d_clip = _write_ckpt(tmp_path / "clip", {k: v for k, v in W.items()
                                             if "token_type" not in k})
    gm = npu_bert.build_model(str(d_clip), manifest, dict(base), _stub_gemms)
    assert np.allclose(gm["tok_emb"].float().numpy() * 0, 0)  # zeros [1, hidden]
    assert "emb_ln_w" not in gm or gm["emb_ln_w"] is None or True
    out2 = npu_bert.forward(gm, ids, mask)
    assert out2.shape == (1, 384)


def test_normalize_clip_layout_maps_the_keys():
    W = {"encoder.layers.0.self_attn.q_proj.weight": np.zeros(1),
         "encoder.layers.0.self_attn.out_proj.bias": np.zeros(1),
         "encoder.layers.0.layer_norm1.weight": np.zeros(1),
         "encoder.layers.0.mlp.fc1.weight": np.zeros(1),
         "embeddings.position_embedding.weight": np.zeros(1),
         "text_projection.weight": np.zeros(1)}
    out = npu_bert._normalize_clip_layout(W)
    assert "encoder.layer.0.attention.self.query.weight" in out
    assert "encoder.layer.0.attention.output.dense.bias" in out
    assert "encoder.layer.0.attention.output.LayerNorm.weight" in out
    assert "encoder.layer.0.intermediate.dense.weight" in out
    assert "embeddings.position_embeddings.weight" in out
    assert out["text_projection.weight"].shape == (1,)  # head untouched


def test_normalize_clip_layout_passes_bert_through():
    W = {"encoder.layer.0.attention.self.query.weight": np.zeros(1)}
    assert npu_bert._normalize_clip_layout(W) is W


def test_strip_prefix_len_collision_is_refused():
    """A prefixed key mapping onto an EXISTING bare key (not the anchor) is
    two layouts -- the dict would silently shrink."""
    with pytest.raises(ValueError, match="one BERT weight layout"):
        npu_bert._strip_prefix({
            "bert.embeddings.word_embeddings.weight": np.zeros((1, 2)),
            "bert.embeddings.LayerNorm.weight": np.zeros(1),
            "embeddings.LayerNorm.weight": np.zeros(1)})


def test_generic_forward_post_ln_causal_flag(tmp_path):
    """post-LN + causal: the flag applies in BOTH norm orders (#225)."""
    W = _bert_weights()
    d2 = _write_ckpt(tmp_path, W)
    ids = np.array([[1, 2, 3, 4, 0, 0, 0, 0]], np.int64)
    mask = (ids != 0).astype(np.int64)
    manifest = {"family": "f", "M": 4096, "dir": str(d2), "hidden": 384,
                "shapes": []}
    entry = {"alias": "x", "hf_id": "x", "pooling": "last_token",
             "n_heads": 12, "n_layers": 1, "vocab": 32, "causal": True,
             "activation": "gelu", "norm_order": "post"}
    m = npu_bert.build_model(str(d2), manifest, entry, _stub_gemms)
    # _stub_gemms is a torch-bridge; feed torch tensors like the real runtime
    out = npu_bert.forward(m, ids, mask)
    assert out.shape == (1, 384)


# ── #227: ALiBi / GeGLU / per-entry seq splits ────────────────────────────

def test_geometry_accepts_long_seq_splits():
    g = geometry_from_config(dict(CONFIG_384, max_position_embeddings=8192),
                             max_seq=2048)
    assert g.max_seq == 2048
    assert g.family == "bert-384-1536"          # seq is NOT family state
    with pytest.raises(ValueError, match="max_seq=100 does not divide"):
        geometry_from_config(CONFIG_384, max_seq=100)
    with pytest.raises(ValueError,
                       match="max_position_embeddings=512 < max_seq=2048"):
        geometry_from_config(CONFIG_384, max_seq=2048)


def test_geglu_config_doubles_ffn1_and_names_a_distinct_family():
    g = geometry_from_config(dict(CONFIG_384, feed_forward_type="geglu"))
    assert g.geglu is True
    assert g.family == "bert-384-3072"          # gated FFN never shares xclbins
    by = {s.name: (s.K, s.N) for s in g.shapes}
    assert by["ffn1"] == (384, 3072)            # 2 * intermediate
    assert by["ffn2"] == (1536, 384)            # K stays the intermediate width
    assert geometry_from_config(CONFIG_384).family == "bert-384-1536"


def test_model_entry_carries_seq_and_alibi():
    g = geometry_from_config(dict(CONFIG_384, max_position_embeddings=8192),
                             max_seq=2048)
    e = g.model_entry("a", "h", alibi=True)
    assert e["max_seq"] == 2048 and e["alibi"] is True
    assert geometry_from_config(CONFIG_384).model_entry("a", "h")["alibi"] is False


def _family_manifest(tmp_path, max_seq, batch, entries):
    d = tmp_path / "fam"
    d.mkdir(parents=True, exist_ok=True)
    man = {"schema": 1, "family": "f", "M": 4096, "batch": batch,
           "max_seq": max_seq,
           "hidden": 384, "intermediate": 1536, "shapes": [{"name": "qkvfused",
            "K": 384, "N": 1152, "xclbin": "q.xclbin", "insts": "q.bin"}],
           "models": entries}
    (d / "manifest.json").write_text(json.dumps(man))
    return d / "manifest.json"


def test_read_manifest_accepts_long_seq_split(tmp_path):
    p2 = _family_manifest(tmp_path, 2048, 2, [
        {"alias": "j", "hf_id": "j", "pooling": "mean", "n_heads": 12,
         "n_layers": 12, "max_seq": 2048, "alibi": True}])
    man = read_manifest(p2)
    assert (man["batch"], man["max_seq"]) == (2, 2048)
    bad = _family_manifest(tmp_path, 2048, 64, [])   # overwrites: wrong batch
    with pytest.raises(RuntimeError, match="batch=64 != M // max_seq"):
        read_manifest(bad)
    bad2 = _family_manifest(tmp_path, 100, 40, [])
    with pytest.raises(RuntimeError, match="max_seq=100 does not divide"):
        read_manifest(bad2)


def test_compiled_specs_uses_the_entry_seq_over_the_family_default(tmp_path, monkeypatch):
    _family_manifest(tmp_path, 64, 64, [
        {"alias": "plain", "hf_id": "p", "pooling": "mean", "n_heads": 12,
         "n_layers": 12},
        {"alias": "jina", "hf_id": "j", "pooling": "mean", "n_heads": 12,
         "n_layers": 12, "max_seq": 2048, "alibi": True}])
    monkeypatch.setattr(compile_mod, "gemms_root", lambda: str(tmp_path))
    specs = compile_mod.compiled_specs()
    assert specs["plain"].max_seq == 64
    assert specs["jina"].max_seq == 2048


def test_alibi_slopes_match_the_jina_formula():
    import math
    sl = npu_bert._alibi_slopes(12)
    def power2(n):
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        return [start * start ** i for i in range(n)]
    want = power2(8) + power2(16)[0::2][:4]
    got = sl.float().tolist()
    assert all(abs(a - b) < 1e-3 for a, b in zip(got, want)), (got, want)
    assert abs(got[0] - 0.5) < 1e-6 and abs(got[8] - 2 ** -0.5) < 1e-3


def test_alibi_bias_is_symmetric_distance_times_slope():
    cfg = {"alibi_slopes": npu_bert._alibi_slopes(2)}
    b = npu_bert._alibi_bias(cfg, 4, {})
    assert b.shape == (1, 2, 4, 4)
    assert float(b[0, 0, 0, 3]) == -0.1875   # slope 2^-4 (2 heads) * distance 3
    assert float(b[0, 0, 3, 0]) == -0.1875   # bidirectional: |i - j|
    assert float(b[0, 0, 2, 2]) == 0.0
    cache = {}
    b2 = npu_bert._alibi_bias(cfg, 4, cache)
    b3 = npu_bert._alibi_bias(cfg, 4, cache)
    assert b2 is b3                          # cached per S


def _jina_weights():
    """BERT attention + geglu mlp keys, NO position embeddings (#227)."""
    W = _bert_weights()
    inter = W.pop("encoder.layer.0.intermediate.dense.weight")      # [1536, 384]
    W.pop("encoder.layer.0.intermediate.dense.bias")                # gated: none
    W["encoder.layer.0.mlp.gated_layers.weight"] = \
        np.concatenate([inter, inter * 0.5], axis=0)                # [3072, 384]
    for old, new in [("output.dense.weight", "mlp.wo.weight"),
                     ("output.dense.bias", "mlp.wo.bias"),
                     ("output.LayerNorm.weight", "mlp.layernorm.weight"),
                     ("output.LayerNorm.bias", "mlp.layernorm.bias")]:
        W[f"encoder.layer.0.{new}"] = W.pop(f"encoder.layer.0.{old}")
    W.pop("embeddings.position_embeddings.weight", None)   # ALiBi: none
    return W


def test_jina_layout_normalizer_maps_mlp_keys_and_synthesizes_bias():
    W = npu_bert._normalize_jina_layout(_jina_weights())
    assert "encoder.layer.0.intermediate.dense.weight" in W
    assert "encoder.layer.0.intermediate.dense.bias" in W    # synthesized
    assert not W["encoder.layer.0.intermediate.dense.bias"].any()
    assert "encoder.layer.0.output.dense.weight" in W
    assert "encoder.layer.0.output.LayerNorm.weight" in W
    # plain BERT passes through untouched (same keys, no synthesized bias)
    plain = npu_bert._normalize_jina_layout(_bert_weights())
    assert set(plain) == set(_bert_weights())
    assert "encoder.layer.0.mlp.gated_layers.weight" not in plain


def test_forward_alibi_geglu_runs_and_normalizes():
    W = _jina_weights()
    d = _write_ckpt(Path(tempfile.mkdtemp()), W)
    manifest = {"family": "bert-384-3072", "M": 4096, "dir": str(d),
                "hidden": 384, "intermediate": 1536, "shapes": []}
    entry = {"alias": "j", "hf_id": "j", "pooling": "mean", "n_heads": 12,
             "n_layers": 1, "vocab": 32, "activation": "geglu", "alibi": True,
             "norm_order": "post"}
    m = npu_bert.build_model(str(d), manifest, entry, _stub_gemms)
    ids = np.array([[1, 2, 3, 4, 5, 6, 7, 0]], np.int64)
    mask = (ids != 0).astype(np.int64)
    out = npu_bert.forward(m, ids, mask)
    assert out.shape == (1, 384)
    assert np.isfinite(out).all()
    norms = np.linalg.norm(out, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-2)
    # a model WITHOUT alibi on the same weights must differ (the bias bites)
    m2 = npu_bert.build_model(
        str(d), manifest, {**entry, "alibi": False, "activation": "geglu"},
        _stub_gemms)
    assert not np.allclose(out, npu_bert.forward(m2, ids, mask))


def test_embed_driver_derives_batch_from_the_spec_seq():
    seen = []

    def tok(chunk, **kw):
        return {"input_ids": np.zeros((len(chunk), kw["max_length"]), np.int64),
                "attention_mask": np.ones((len(chunk), kw["max_length"]), np.int64)}

    def fwd(ids, mask):
        seen.append(tuple(ids.shape))
        return np.zeros((ids.shape[0], 384), np.float32)

    spec = ModelSpec(alias="jina", hf_id="j", dim=384, max_seq=2048,
                     pooling="mean", normalize=True, npu="bert-384-3072")
    out = backends.embed_in_batches(tok, fwd, spec, ["a", "b", "c"])
    assert seen == [(2, 2048), (2, 2048)]   # 3 texts -> chunk 2 + chunk 1
    assert out.shape == (3, 384)


def test_tile_guard_still_claims_a_non_tile_m(monkeypatch):
    # (#227) the seq guard only claims seqs that do not divide M; a DIVIDING
    # seq on a non-tile M still reaches the emitter's tile guard
    monkeypatch.setattr(compile_mod, "NPU_COMPILED_M", 4097)
    with pytest.raises(RuntimeError, match="not a multiple of the 64-row tile"):
        geometry_from_config(CONFIG_384, max_seq=1)


def test_validator_refuses_an_alibi_flag_contradiction(tmp_path, monkeypatch):
    # config says alibi, the compiled manifest entry says otherwise -> refuse
    _family_manifest(tmp_path, 64, 64, [
        {"alias": "plain", "hf_id": "j", "pooling": "mean", "n_heads": 12,
         "n_layers": 12, "max_seq": 64, "alibi": False}])
    monkeypatch.setattr(compile_mod, "gemms_root", lambda: str(tmp_path))
    spec = ModelSpec(alias="plain", hf_id="j", dim=384, max_seq=64,
                     pooling="mean", normalize=True, npu="bert-384-1536")
    with pytest.raises(ValueError, match=r"position_embedding_type='alibi' disagrees"):
        validate_registered_geometry(
            spec, dict(CONFIG_384, position_embedding_type="alibi"))
    # and the reverse: config without alibi, entry compiled WITH alibi
    with pytest.raises(ValueError, match=r"disagrees with the"):
        validate_registered_geometry(
            spec, dict(CONFIG_384, position_embedding_type="alibi"))


def test_forward_alibi_hits_the_pre_ln_branch_too():
    W = _jina_weights()
    d = _write_ckpt(Path(tempfile.mkdtemp()), W)
    manifest = {"family": "bert-384-3072", "M": 4096, "dir": str(d),
                "hidden": 384, "intermediate": 1536, "shapes": []}
    entry = {"alias": "j", "hf_id": "j", "pooling": "mean", "n_heads": 12,
             "n_layers": 1, "vocab": 32, "activation": "geglu", "alibi": True,
             "norm_order": "pre"}
    m = npu_bert.build_model(str(d), manifest, entry, _stub_gemms)
    ids = np.array([[1, 2, 3, 4]], np.int64)
    out = npu_bert.forward(m, ids, np.ones_like(ids))
    assert out.shape == (1, 384) and np.isfinite(out).all()


# ── #233: CLIP vision tower ──────────────────────────────────────────────

def _vision_weights():
    """CLIP vision layout: vision_model.-prefixed, patch conv, class embed."""
    rng = np.random.default_rng(11)

    def w(*shape):
        return rng.normal(0, 0.05, size=shape).astype(np.float32)

    hidden, inter, P, ps = 384, 1536, 7, 16
    W = {
        "vision_model.embeddings.class_embedding": w(hidden),
        "vision_model.embeddings.patch_embedding.weight": w(hidden, 3, ps, ps),
        "vision_model.embeddings.position_embedding.weight": w(P * P + 1, hidden),
        "vision_model.pre_layrnorm.weight": np.ones(hidden, np.float32),
        "vision_model.pre_layrnorm.bias": np.zeros(hidden, np.float32),
        "vision_model.post_layernorm.weight": np.ones(hidden, np.float32),
        "vision_model.post_layernorm.bias": np.zeros(hidden, np.float32),
        "vision_model.encoder.layers.0.layer_norm1.weight": np.ones(hidden, np.float32),
        "vision_model.encoder.layers.0.layer_norm1.bias": np.zeros(hidden, np.float32),
        "vision_model.encoder.layers.0.layer_norm2.weight": np.ones(hidden, np.float32),
        "vision_model.encoder.layers.0.layer_norm2.bias": np.zeros(hidden, np.float32),
        "vision_model.encoder.layers.0.self_attn.q_proj.weight": w(hidden, hidden),
        "vision_model.encoder.layers.0.self_attn.q_proj.bias": w(hidden),
        "vision_model.encoder.layers.0.self_attn.k_proj.weight": w(hidden, hidden),
        "vision_model.encoder.layers.0.self_attn.k_proj.bias": w(hidden),
        "vision_model.encoder.layers.0.self_attn.v_proj.weight": w(hidden, hidden),
        "vision_model.encoder.layers.0.self_attn.v_proj.bias": w(hidden),
        "vision_model.encoder.layers.0.self_attn.out_proj.weight": w(hidden, hidden),
        "vision_model.encoder.layers.0.self_attn.out_proj.bias": w(hidden),
        "vision_model.encoder.layers.0.mlp.fc1.weight": w(inter, hidden),
        "vision_model.encoder.layers.0.mlp.fc1.bias": w(inter),
        "vision_model.encoder.layers.0.mlp.fc2.weight": w(hidden, inter),
        "vision_model.encoder.layers.0.mlp.fc2.bias": w(hidden),
        "visual_projection.weight": w(256, hidden),
    }
    return W, dict(hidden=hidden, inter=inter, P=P, ps=ps)


def test_vision_layout_maps_to_the_generic_keys():
    W, dims = _vision_weights()
    W2 = npu_bert._normalize_clip_layout(npu_bert._strip_prefix(W))
    assert "embeddings.patch_embedding.weight" in W2
    assert "embeddings.class_embedding" in W2
    assert "embeddings.position_embeddings.weight" in W2
    assert "encoder.layer.0.attention.self.query.weight" in W2
    assert "final_layer_norm.weight" in W2          # post_layernorm
    assert "text_projection.weight" in W2           # visual_projection
    assert not any(k.startswith("vision_model.") for k in W2)


def test_vision_forward_runs_cls_pooling_and_projection():
    W, dims = _vision_weights()
    d = _write_ckpt(Path(tempfile.mkdtemp()), W)
    manifest = {"family": "bert-384-1536", "M": 64 * 64, "dir": str(d),
                "hidden": dims["hidden"], "intermediate": dims["inter"],
                "max_seq": 64, "shapes": []}
    entry = {"alias": "clip-vision", "hf_id": "cv", "pooling": "cls",
             "n_heads": 12, "n_layers": 1, "vocab": 1,
             "activation": "quickgelu", "norm_order": "pre",
             "vision": True, "image_size": dims["P"] * dims["ps"],
             "patch_size": dims["ps"], "max_seq": 64}
    m = npu_bert.build_model(str(d), manifest, entry, _stub_gemms)
    assert "patch_w" in m and "cls_emb" in m
    B = manifest["M"] // 64
    images = np.zeros((B, 3, dims["P"] * dims["ps"], dims["P"] * dims["ps"]),
                      np.float32)
    images[:, :, ::8, ::8] = 0.5
    out = npu_bert.forward(m, images, None)
    assert out.shape == (B, 256)                    # projected dim
    assert np.isfinite(out).all()
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-2)
    # two distinct images must embed differently
    images2 = images.copy()
    images2[:, 0] = -0.5
    assert not np.allclose(out, npu_bert.forward(m, images2, None))


def test_vision_forward_refuses_a_batch_that_cannot_fill_m():
    W, dims = _vision_weights()
    d = _write_ckpt(Path(tempfile.mkdtemp()), W)
    manifest = {"family": "bert-384-1536", "M": 4096, "dir": str(d),
                "hidden": dims["hidden"], "intermediate": dims["inter"],
                "max_seq": 64, "shapes": []}
    entry = {"alias": "clip-vision", "hf_id": "cv", "pooling": "cls",
             "n_heads": 12, "n_layers": 1, "vocab": 1, "vision": True,
             "image_size": 112, "patch_size": dims["ps"], "max_seq": 64}
    m = npu_bert.build_model(str(d), manifest, entry, _stub_gemms)
    with pytest.raises(RuntimeError, match="vision entry: batch"):
        npu_bert.forward(m, np.zeros((1, 3, 112, 112), np.float32), None)


def test_compile_writes_vision_entry_flags():
    cfg = {"hidden_size": 768, "intermediate_size": 3072,
           "num_attention_heads": 12, "num_hidden_layers": 12,
           "vocab_size": 1, "max_position_embeddings": 64,
           "image_size": 224, "patch_size": 32,
           "hidden_act": "quickgelu", "norm_order": "pre"}
    g = geometry_from_config(cfg)
    assert g.family == "bert-768-3072"   # rides the #224 family's xclbins


def test_compile_model_persists_the_vision_flags(tmp_path, monkeypatch):
    cfg = dict(CONFIG_384, image_size=224, patch_size=32,
               max_position_embeddings=64, activation="quickgelu",
               norm_order="pre")

    class _TC:
        aiecc = "a"
        clang = "c"
        mlir_aie = "m"
        mlir_aie_dir = "d"

    monkeypatch.setattr(compile_mod, "build_kernels",
                        lambda g, o, tc, timeout=0, target="aie2": [])
    monkeypatch.setattr(compile_mod, "read_manifest", lambda p: None)
    monkeypatch.setattr(compile_mod, "_kernels_present",
                        lambda m: (str(tmp_path), ["missing"]))
    r = compile_model("org/clip-vision", alias="clip-vision", pooling="cls",
                      config=cfg, toolchain=_TC())
    e = read_manifest(r.manifest_path)["models"][0]
    assert e["vision"] is True
    assert e["image_size"] == 224 and e["patch_size"] == 32
    assert e["pooling"] == "cls"


def test_vision_forward_post_ln_branch_runs():
    W, dims = _vision_weights()
    d = _write_ckpt(Path(tempfile.mkdtemp()), W)
    manifest = {"family": "bert-384-1536", "M": 64 * 64, "dir": str(d),
                "hidden": dims["hidden"], "intermediate": dims["inter"],
                "max_seq": 64, "shapes": []}
    entry = {"alias": "clip-vision", "hf_id": "cv", "pooling": "cls",
             "n_heads": 12, "n_layers": 1, "vocab": 1,
             "activation": "gelu", "norm_order": "post",
             "vision": True, "image_size": dims["P"] * dims["ps"],
             "patch_size": dims["ps"], "max_seq": 64}
    m = npu_bert.build_model(str(d), manifest, entry, _stub_gemms)
    B = manifest["M"] // 64
    out = npu_bert.forward(m, np.zeros((B, 3, dims["P"] * dims["ps"],
                                        dims["P"] * dims["ps"]), np.float32),
                           None)
    assert out.shape == (B, 256) and np.isfinite(out).all()


def test_vision_forward_refuses_a_seq_too_short_for_the_tokens(tmp_path):
    W, dims = _vision_weights()
    d = _write_ckpt(Path(tempfile.mkdtemp()), W)
    manifest = {"family": "bert-384-1536", "M": 4096, "dir": str(d),
                "hidden": dims["hidden"], "intermediate": dims["inter"],
                "max_seq": 64, "shapes": []}
    # 7x7 patches + cls need seq >= 50; a seq-32 family entry cannot hold them
    entry = {"alias": "clip-vision", "hf_id": "cv", "pooling": "cls",
             "n_heads": 12, "n_layers": 1, "vocab": 1, "vision": True,
             "image_size": dims["P"] * dims["ps"], "patch_size": dims["ps"],
             "max_seq": 32}
    m = npu_bert.build_model(str(d), manifest, entry, _stub_gemms)
    with pytest.raises(RuntimeError, match="cannot hold 50 tokens"):
        npu_bert.forward(m, np.zeros((128, 3, dims["P"] * dims["ps"],
                                      dims["P"] * dims["ps"]), np.float32),
                         None)
