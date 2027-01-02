"""Device-free tests for engine provisioning/doctor/selftest (#207)."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import urllib.error

import numpy as np
import pytest

from engine import cli, models, provision
from xdna_npu.errors import StackNotReadyError
from xdna_npu.validate import Check, Status


@pytest.fixture
def cache(monkeypatch, tmp_path):
    home = tmp_path / "cache"
    monkeypatch.setattr(models, "XDNA_HOME", str(home))
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path / "gemms"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-empty"))
    monkeypatch.delenv("XDNA_WEIGHTS_MINILM", raising=False)
    monkeypatch.delenv("QWEN_WEIGHTS", raising=False)
    monkeypatch.delenv("XDNA_QWEN_ROOT", raising=False)
    for alias, spec in list(models.REGISTRY.items()):
        monkeypatch.setitem(
            models.REGISTRY, alias,
            dataclasses.replace(spec, weights_dir=str(home / "weights" / alias)))
    return tmp_path


def _fake_artifacts(monkeypatch, files=None):
    files = files or {
        "a.xclbin": b"alpha-kernel",
        "a.insts.txt": b"alpha-insts",
    }
    items = []
    for dest, content in files.items():
        items.append((
            dest, f"kernels/fake/{dest}", len(content),
            hashlib.sha256(content).hexdigest(), content,
        ))
    manifest = tuple((dest, src, size, sha) for dest, src, size, sha, _ in items)
    monkeypatch.setitem(provision.KERNEL_ARTIFACTS, "bert384", manifest)
    return {(provision.KERNEL_REPO, src): content
            for _dest, src, _size, _sha, content in items}


class FakeStore:
    def __init__(self, files):
        self.files = dict(files)
        self.fetch_calls = []
        self.describe_calls = []

    def describe(self, repo_id, source):
        self.describe_calls.append((repo_id, source))
        if (repo_id, source) not in self.files:
            raise provision.ProvisionError(f"missing {repo_id}:{source}")
        data = self.files[(repo_id, source)]
        return provision.ExpectedFile(
            sha256=hashlib.sha256(data).hexdigest(), size=len(data))

    def fetch(self, repo_id, source, dest):
        self.fetch_calls.append((repo_id, source))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.files[(repo_id, source)])


def _minilm_config() -> bytes:
    """A real minimal bert384 config: prepare validates it since #222."""
    return json.dumps({
        "model_type": "bert", "hidden_size": 384, "intermediate_size": 1536,
        "num_attention_heads": 12, "num_hidden_layers": 6,
        "vocab_size": 30522, "max_position_embeddings": 512,
    }).encode()


def _weights_files(spec):
    """Per-family weight fixtures: whatever `_weight_files_for` demands (#223)."""
    hf_id = spec.hf_id
    return {
        (hf_id, name): (_minilm_config() if name == "config.json"
                        else f"{hf_id}/{name}".encode())
        for name in provision._weight_files_for(spec)
    }


def _store_for(spec, kernel_files=None, weights=None):
    files = {}
    files.update(weights if weights is not None else _weights_files(spec))
    files.update(kernel_files or {})
    return FakeStore(files)


def _write_weights(cache, alias, spec):
    d = cache / "cache" / "weights" / alias
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.safetensors").write_bytes(b"weights")
    return d


def _write_fake_kernels(monkeypatch, cache, files=None):
    files = files or {"a.xclbin": b"alpha-kernel", "a.insts.txt": b"alpha-insts"}
    kernel_files = _fake_artifacts(monkeypatch, files)
    root = cache / "gemms" / "minilm-gemms-bf16-M4096"
    root.mkdir(parents=True, exist_ok=True)
    for dest, content in files.items():
        (root / dest).write_bytes(content)
    return root, kernel_files


# ─── built-in artifact manifest shape ──────────────────────────────────────

def test_builtin_kernel_manifest_pins_sha256_and_dest_names():
    assert set(provision.KERNEL_ARTIFACTS) == {"bert384", "qwen",
                                               "qwen-rerank"}
    assert provision.KERNEL_ARTIFACTS["qwen-rerank"] is \
        provision.KERNEL_ARTIFACTS["qwen"]
    for family, rows in provision.KERNEL_ARTIFACTS.items():
        assert len(rows) == 8, family
        dests = [r[0] for r in rows]
        assert len(set(dests)) == 8
        for dest, source, size, sha in rows:
            assert dest in {
                "qkvfused.xclbin", "qkvfused.insts.txt", "qkv.xclbin",
                "qkv.insts.txt", "ffn1.xclbin", "ffn1.insts.txt",
                "ffn2.xclbin", "ffn2.insts.txt", "o.xclbin", "o.insts.txt",
                "gate_up.xclbin", "gate_up.insts.txt", "down.xclbin",
                "down.insts.txt"}, dest
            assert len(sha) == 64 and size > 0 and source.startswith("kernels/")


# ─── file verification ────────────────────────────────────────────────────

def test_verify_file_checks_missing_size_sha256_sha1_and_no_digest(tmp_path):
    f = tmp_path / "x"
    assert "missing" in provision.verify_file(f, provision.ExpectedFile(sha256="a" * 64))
    f.write_bytes(b"hello")
    assert provision.verify_file(
        f, provision.ExpectedFile(sha256=hashlib.sha256(b"hello").hexdigest(),
                                  size=5)) is None
    assert "size" in provision.verify_file(f, provision.ExpectedFile(sha256="a" * 64, size=1))
    assert "sha256" in provision.verify_file(
        f, provision.ExpectedFile(sha256="a" * 64, size=5))
    blob = b"blob 5\0hello"
    assert provision.verify_file(
        f, provision.ExpectedFile(sha1=hashlib.sha1(blob).hexdigest(), size=5)) is None
    assert "sha1" in provision.verify_file(
        f, provision.ExpectedFile(sha1="0" * 40, size=5))
    assert "no expected digest" in provision.verify_file(f, provision.ExpectedFile())


# ─── HF store ──────────────────────────────────────────────────────────────

class _Resp:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps(self.payload).encode()


def test_hf_store_describe_uses_lfs_sha256_then_git_sha1_and_caches(monkeypatch):
    calls = []

    def fake_urlopen(url, timeout):
        calls.append(url)
        return _Resp([
            {"type": "file", "path": "model.safetensors", "size": 10,
             "lfs": {"oid": "a" * 64}},
            {"type": "file", "path": "config.json", "size": 2, "oid": "b" * 40},
            {"type": "directory", "path": "dir"},
        ])

    monkeypatch.setattr(provision.urllib.request, "urlopen", fake_urlopen)
    store = provision.HuggingFaceStore()
    assert store.describe("r", "model.safetensors") == provision.ExpectedFile(
        sha256="a" * 64, size=10)
    assert store.describe("r", "config.json") == provision.ExpectedFile(
        sha1="b" * 40, size=2)
    assert len(calls) == 1
    with pytest.raises(provision.ProvisionError, match="no file"):
        store.describe("r", "missing")
    monkeypatch.setattr(provision.urllib.request, "urlopen",
                        lambda url, timeout: _Resp([
                            {"type": "file", "path": "x", "size": 1}]))
    store2 = provision.HuggingFaceStore()
    with pytest.raises(provision.ProvisionError, match="no digest"):
        store2.describe("r", "x")


def test_hf_store_tree_failure_is_a_provision_error(monkeypatch):
    def boom(url, timeout):
        raise urllib.error.URLError("offline")
    monkeypatch.setattr(provision.urllib.request, "urlopen", boom)
    with pytest.raises(provision.ProvisionError, match="could not read HF tree"):
        provision.HuggingFaceStore().describe("r", "x")


def test_hf_store_fetch_copies_download_and_reports_failures(tmp_path, monkeypatch):
    cached = tmp_path / "cached.bin"
    cached.write_bytes(b"data")
    store = provision.HuggingFaceStore()
    store._download = lambda **kw: str(cached)
    dest = tmp_path / "sub" / "out.bin"
    store.fetch("r", "x", dest)
    assert dest.read_bytes() == b"data"
    store._download = lambda **kw: (_ for _ in ()).throw(OSError("network down"))
    with pytest.raises(provision.ProvisionError, match="download failed"):
        store.fetch("r", "x", tmp_path / "other.bin")
    store2 = provision.HuggingFaceStore()
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", None)
    with pytest.raises(provision.ProvisionError, match="not installed"):
        store2.fetch("r", "x", tmp_path / "other2.bin")


# ─── path resolution ──────────────────────────────────────────────────────

def test_find_weights_path_precedence_and_hf_cache(cache, monkeypatch, tmp_path):
    spec = models.resolve("minilm")
    assert provision.find_weights_path(spec) is None
    env_dir = tmp_path / "env-weights"
    env_dir.mkdir()
    (env_dir / "model.safetensors").write_bytes(b"x")
    monkeypatch.setenv("XDNA_WEIGHTS_MINILM", str(env_dir))
    assert provision.find_weights_path(spec) == env_dir
    monkeypatch.delenv("XDNA_WEIGHTS_MINILM")
    local = _write_weights(cache, "minilm", spec)
    assert provision.find_weights_path(spec) == local
    # HF cache fallback
    (cache / "cache" / "weights" / "minilm").rename(tmp_path / "away")
    hf = cache / "hf" / "hub" / (
        "models--sentence-transformers--all-MiniLM-L6-v2" + "/snapshots/abc")
    hf.mkdir(parents=True)
    (hf / "model.safetensors").write_bytes(b"x")
    monkeypatch.setenv("HF_HOME", str(cache / "hf"))
    assert provision.find_weights_path(spec) == hf


def test_qwen_weights_env_and_local_and_hf_cache(cache, monkeypatch, tmp_path):
    spec = models.resolve("qwen3-0.6b")
    env_file = tmp_path / "qwen.safetensors"
    env_file.write_bytes(b"x")
    monkeypatch.setenv("QWEN_WEIGHTS", str(env_file))
    assert provision.find_weights_path(spec) == tmp_path
    monkeypatch.delenv("QWEN_WEIGHTS")
    local = cache / "cache" / "weights" / "qwen3-0.6b"
    local.mkdir(parents=True)
    (local / "model.safetensors").write_bytes(b"x")
    assert provision.find_weights_path(spec) == local


def test_hf_cache_dir_missing_returns_none(cache):
    assert provision._hf_cache_dir(models.resolve("minilm")) is None


# ─── model status / models report ─────────────────────────────────────────

def test_model_status_fresh_cache_reports_missing_weights_and_kernels(cache, monkeypatch):
    _fake_artifacts(monkeypatch)
    ms = provision.model_status("minilm", xdna_gen="XDNA 1")
    assert ms["weights"] == "missing" and ms["kernels"] == "missing"
    assert ms["status"] == "needs_prepare"
    assert ms["next_command"] == "xdna-embed prepare minilm"
    rep = provision.models_report(xdna_gen="XDNA 1")
    assert rep["schema"] == "xdna-embed-models/1"
    assert rep["cache"]["xdna_home"] == models.XDNA_HOME
    assert any(m["alias"] == "minilm" for m in rep["models"])


def test_model_status_partial_states(cache, monkeypatch, tmp_path):
    _fake_artifacts(monkeypatch)
    spec = models.resolve("minilm")
    local = _write_weights(cache, "minilm", spec)
    ms = provision.model_status("minilm", xdna_gen="XDNA 1")
    assert ms["weights"] == "ready" and ms["kernels"] == "missing"
    assert ms["status"] == "missing_kernels"
    assert ms["next_command"] == "xdna-embed prepare minilm"
    local.rename(tmp_path / "gone")
    root, _ = _write_fake_kernels(monkeypatch, cache)
    ms = provision.model_status("minilm", xdna_gen="XDNA 1")
    assert ms["weights"] == "missing" and ms["kernels"] == "ready"
    assert ms["status"] == "missing_weights"
    _write_weights(cache, "minilm", spec)
    ms = provision.model_status("minilm", xdna_gen="XDNA 1")
    assert ms["status"] == "ready"
    assert "xdna-embed embed -m minilm -b npu" in ms["next_command"]


def test_model_status_target_mismatch_and_cpu_only(cache, monkeypatch):
    _fake_artifacts(monkeypatch)
    spec = models.resolve("minilm")
    _write_weights(cache, "minilm", spec)
    _write_fake_kernels(monkeypatch, cache)
    ms = provision.model_status("minilm", xdna_gen="XDNA 2")
    assert ms["status"] == "target_mismatch"
    assert ms["target_compatible"] is False
    assert "--target aie2p" in ms["next_command"]
    cpu = provision.model_status("org/arbitrary", xdna_gen="XDNA 1")
    assert cpu["status"] == "cpu_only" and cpu["npu"] is None
    assert "-b cpu" in cpu["next_command"]


# ─── prepare: downloads, hashes, idempotency ──────────────────────────────

def test_prepare_downloads_weights_and_kernels_then_is_idempotent(cache, monkeypatch):
    kernel_files = _fake_artifacts(monkeypatch)
    spec = models.resolve("minilm")
    store = _store_for(spec, kernel_files)
    res = provision.prepare_model("minilm", store=store, xdna_gen="XDNA 1")
    assert res["ok"] and res["status"] == "ready" and res["changed"] is True
    assert res["weights"]["status"] == "downloaded"
    assert res["kernels"]["status"] == "downloaded"
    assert set(res["downloaded"]) >= set(provision.WEIGHT_FILES)
    assert (cache / "cache" / "weights" / "minilm" / "model.safetensors").is_file()
    assert (cache / "gemms" / "minilm-gemms-bf16-M4096" / "a.xclbin").is_file()
    n_fetch = len(store.fetch_calls)
    res2 = provision.prepare_model("minilm", store=store, xdna_gen="XDNA 1")
    assert res2["ok"] and res2["changed"] is False
    assert res2["downloaded"] == []
    assert len(store.fetch_calls) == n_fetch
    assert res2["weights"]["status"] == "ready"
    assert res2["kernels"]["status"] == "ready"


def test_prepare_repairs_corrupted_existing_artifact(cache, monkeypatch):
    kernel_files = _fake_artifacts(monkeypatch)
    spec = models.resolve("minilm")
    root, _ = _write_fake_kernels(monkeypatch, cache)
    (root / "a.xclbin").write_bytes(b"corrupt")
    _write_weights(cache, "minilm", spec)
    store = _store_for(spec, kernel_files)
    res = provision.prepare_model("minilm", store=store, xdna_gen="XDNA 1")
    assert res["ok"] and res["changed"]
    assert (root / "a.xclbin").read_bytes() == b"alpha-kernel"
    assert any((provision.KERNEL_REPO, "kernels/fake/a.xclbin") == c
               for c in store.fetch_calls)


def test_prepare_configures_qwen_kernel_root_and_downloads(cache, monkeypatch, tmp_path):
    qwen_files = {
        (provision.KERNEL_REPO, f"kernels/fake/{d}"): content
        for d, content in {"a.xclbin": b"qwen-x", "a.insts.txt": b"qwen-i"}.items()
    }
    items = []
    for dest, content in {"a.xclbin": b"qwen-x", "a.insts.txt": b"qwen-i"}.items():
        from_dest = dest
        src = f"kernels/fake/{dest}"
        items.append((from_dest, src, len(content),
                      hashlib.sha256(content).hexdigest()))
    monkeypatch.setitem(provision.KERNEL_ARTIFACTS, "qwen", tuple(items))
    spec = models.resolve("qwen3-0.6b")
    store = _store_for(spec, qwen_files)
    res = provision.prepare_model("qwen3-0.6b", store=store, xdna_gen="XDNA 1")
    assert res["ok"] and res["kernels"]["status"] == "downloaded"
    root = cache / "cache" / "iron" / "gemms" / "qwen-gemms-bf16"
    assert (root / "a.xclbin").read_bytes() == b"qwen-x"


def test_prepare_bad_checksum_raises_and_leaves_no_partial(cache, monkeypatch):
    spec = models.resolve("minilm")
    files = _weights_files(spec)
    items = [("a.xclbin", "kernels/fake/a.xclbin", 10, "0" * 64)]
    monkeypatch.setitem(provision.KERNEL_ARTIFACTS, "bert384", tuple(items))
    files[(provision.KERNEL_REPO, "kernels/fake/a.xclbin")] = b"wrong"
    _write_weights(cache, "minilm", spec)
    store = FakeStore(files)
    with pytest.raises(provision.ProvisionError, match="checksum mismatch"):
        provision.prepare_model("minilm", store=store, xdna_gen="XDNA 1")
    dest = cache / "gemms" / "minilm-gemms-bf16-M4096" / "a.xclbin"
    assert not dest.exists()
    assert not dest.with_name("a.xclbin.part").exists()


def test_prepare_store_metadata_missing_or_invalid_is_reported(cache, monkeypatch):
    store = FakeStore({})   # no weights metadata; describe raises
    with pytest.raises(provision.ProvisionError, match="missing"):
        provision.prepare_model("minilm", store=store, xdna_gen="XDNA 1")


def test_prepare_cpu_only_model_needs_no_network(cache):
    store = FakeStore({})
    res = provision.prepare_model("org/cpu-only", store=store)
    assert res["ok"] and res["status"] == "cpu_only"
    assert store.fetch_calls == []


def test_prepare_compiled_family_requires_compile_or_action():
    # Isolated gemms root AND isolated user cache (#222: a leftover junk
    # config.json in the real ~/.cache/xdna-npu used to leak into this test).
    import shutil
    import tempfile
    monkeypatch = pytest.MonkeyPatch()
    user_cache = tempfile.mkdtemp()
    monkeypatch.setenv("XDG_CACHE_HOME", user_cache)
    try:
        monkeypatch.setenv("XDNA_GEMM_ROOT", "/tmp/nonexistent-xdna-gemms-207")
        from engine.compile import geometry_from_config, write_manifest
        cfg768 = {
            "model_type": "bert", "hidden_size": 768, "intermediate_size": 3072,
            "num_attention_heads": 12, "num_hidden_layers": 12, "vocab_size": 30522,
            "max_position_embeddings": 512}
        geom = geometry_from_config(cfg768)
        # register a compiled alias without kernel files
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            td = __import__("pathlib").Path(td)
            monkeypatch.setenv("XDNA_GEMM_ROOT", str(td))
            write_manifest({
                "family": geom.family, "M": 4096, "batch": 64, "max_seq": 64,
                "hidden": geom.hidden, "intermediate": geom.intermediate,
                "shapes": [{"name": s.name, "K": s.K, "N": s.N,
                            "xclbin": f"{s.name}.xclbin",
                            "insts": f"{s.name}.insts.bin",
                            "xclbin_bytes": 10, "insts_bytes": 4,
                            "xclbin_sha256": "0" * 64} for s in geom.shapes],
                "models": [geom.model_entry("org/compiled", "org/compiled")],
            }, td / geom.family / "manifest.json")
            compiled_spec = models.resolve("org/compiled")
            weights = _weights_files(compiled_spec)
            # a compiled 768-family model ships ITS geometry, not minilm's
            # (#222: prepare validates config vs family)
            weights[("org/compiled", "config.json")] = json.dumps(cfg768).encode()
            store = FakeStore(weights)
            res = provision.prepare_model("org/compiled", store=store,
                                          xdna_gen="XDNA 1")
            assert not res["ok"] and res["status"] == "action_required"
            assert "--target aie2" in res["next_command"]
            called = []
            def fake_compile(model, **kw):
                called.append((model, kw))
                for sh in geom.shapes:
                    (td / geom.family / f"{sh.name}.xclbin").write_bytes(b"x")
                    (td / geom.family / f"{sh.name}.insts.bin").write_bytes(b"x")
                return None
            res = provision.prepare_model("org/compiled", store=store,
                                          compile_if_missing=True,
                                          compile_fn=fake_compile, xdna_gen="XDNA 1")
            assert called and called[0][0] == "org/compiled"
            assert res["ok"] and res["kernels"]["status"] == "compiled"
    finally:
        monkeypatch.undo()
        shutil.rmtree(user_cache, ignore_errors=True)


def test_prepare_compile_failure_is_reported(cache, monkeypatch):
    spec = models.resolve(
        "org/compiled-fail")
    # force a non-published family spec via compile manifest in a fresh root
    from engine.compile import geometry_from_config, write_manifest
    geom = geometry_from_config({
        "model_type": "bert", "hidden_size": 768, "intermediate_size": 3072,
        "num_attention_heads": 12, "num_hidden_layers": 12, "vocab_size": 30522,
        "max_position_embeddings": 512})
    root = cache / "gemms-fail"
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(root))
    write_manifest({
        "family": geom.family, "M": 4096, "batch": 64, "max_seq": 64,
        "hidden": geom.hidden, "intermediate": geom.intermediate,
        "shapes": [{"name": s.name, "K": s.K, "N": s.N,
                    "xclbin": f"{s.name}.xclbin",
                    "insts": f"{s.name}.insts.bin",
                    "xclbin_bytes": 10, "insts_bytes": 4,
                    "xclbin_sha256": "0" * 64} for s in geom.shapes],
        "models": [geom.model_entry("org/fail", "org/fail")],
    }, root / geom.family / "manifest.json")
    _write_weights(cache, "org/fail", spec)
    def boom(*a, **k):
        raise StackNotReadyError("no toolchain")
    res = provision.prepare_model("org/fail", compile_if_missing=True,
                                  compile_fn=boom, xdna_gen="XDNA 1")
    assert res["ok"] is False and res["status"] == "error"
    assert res["kernels"]["status"] == "compile_failed"
    assert "no toolchain" in res["error"]


# ─── doctor ───────────────────────────────────────────────────────────────

def _patch_doctor(monkeypatch, *, device=True, memlock_status="PASS",
                  xrt=True, pyxrt=True, toolchain=True, gen="XDNA 1"):
    import engine.backends as backends
    import engine.compile as comp
    monkeypatch.setattr(backends, "npu_available", lambda: device)
    monkeypatch.setattr(backends, "npu_device_node", lambda: "/dev/accel/accel0" if device else None)
    monkeypatch.setattr(
        provision, "memlock_check",
        lambda: Check("memlock", Status[memlock_status], "detail", "hint"))
    monkeypatch.setattr(provision.shutil, "which",
                        lambda n: "/usr/bin/xrt-smi" if xrt else None)
    monkeypatch.setattr(provision, "_has_pyxrt", lambda: pyxrt)
    if toolchain:
        monkeypatch.setattr(comp, "find_toolchain", lambda: object())
    else:
        monkeypatch.setattr(comp, "find_toolchain",
                            lambda: (_ for _ in ()).throw(StackNotReadyError("no aiecc")))
    monkeypatch.setattr(provision, "machine_generation", lambda: gen)


def test_doctor_healthy_exits_zero_and_separates_categories(cache, monkeypatch):
    _fake_artifacts(monkeypatch)
    spec = models.resolve("minilm")
    _write_weights(cache, "minilm", spec)
    _write_fake_kernels(monkeypatch, cache)
    _patch_doctor(monkeypatch)
    rep = provision.doctor_report("minilm")
    assert rep["schema"] == "xdna-embed-doctor/1"
    assert rep["exit_code"] == 0 and rep["status"] == "ok"
    assert all(c["status"] == "PASS" for c in rep["checks"])
    assert {c["category"] for c in rep["checks"]} == {"device", "model"}


def test_doctor_model_artifacts_failure_exits_two_with_commands(cache, monkeypatch):
    _fake_artifacts(monkeypatch)
    _patch_doctor(monkeypatch)
    rep = provision.doctor_report("minilm")
    assert rep["exit_code"] == 2 and rep["status"] == "model_artifacts_failure"
    by_id = {c["id"]: c for c in rep["checks"]}
    assert by_id["weights"]["status"] == "FAIL"
    assert by_id["weights"]["next_command"] == "xdna-embed prepare minilm"
    assert by_id["kernels"]["next_command"] == "xdna-embed prepare minilm"


def test_doctor_device_failure_exits_one_and_container_route(cache, monkeypatch):
    _patch_doctor(monkeypatch, device=False, memlock_status="FAIL",
                  xrt=False, pyxrt=False, toolchain=False, gen="XDNA 1")
    rep = provision.doctor_report("minilm")
    assert rep["exit_code"] == 1 and rep["status"] == "device_stack_failure"
    by_id = {c["id"]: c for c in rep["checks"]}
    assert by_id["device"]["next_command"] == "xdna-npu setup"
    assert by_id["xrt_pyxrt"]["next_command"] == "./containers/npu-stack/run.sh"
    assert by_id["mlir_aie"]["status"] == "WARN"


def test_doctor_unknown_model_and_target_mismatch(cache, monkeypatch):
    _fake_artifacts(monkeypatch)
    _patch_doctor(monkeypatch, gen="XDNA 2")
    rep = provision.doctor_report("org/unknown")
    by_id = {c["id"]: c for c in rep["checks"]}
    assert by_id["model_resolution"]["status"] == "FAIL"
    assert by_id["model_resolution"]["next_command"] == "xdna-embed compile org/unknown"
    _write_weights(cache, "minilm", models.resolve("minilm"))
    _write_fake_kernels(monkeypatch, cache)
    _patch_doctor(monkeypatch, gen="XDNA 2")
    rep = provision.doctor_report("minilm")
    by_id = {c["id"]: c for c in rep["checks"]}
    assert by_id["kernel_target"]["status"] == "FAIL"
    assert "--target aie2p" in by_id["kernel_target"]["next_command"]


# ─── selftest ─────────────────────────────────────────────────────────────

class _Eng:
    def __init__(self, vecs):
        self.vecs = vecs

    def embed(self, texts):
        return np.asarray(self.vecs, dtype=np.float32)[:len(texts)]


def test_selftest_ok_mismatch_and_unavailable_paths(cache):
    vecs = [[1.0, 0.0], [0.0, 1.0]]
    def factory(name, spec):
        if name == "npu":
            return _Eng(vecs)
        return _Eng(vecs)
    rep = provision.selftest_report("minilm", ["a", "b"], make_backend_fn=factory)
    assert rep["ok"] and rep["status"] == "ok" and rep["cos_min"] == pytest.approx(1.0)
    assert rep["backends"]["cpu"]["available"] and rep["backends"]["npu"]["available"]

    def bad_npu(name, spec):
        if name == "npu":
            return _Eng([[0.0, 1.0], [1.0, 0.0]])
        return _Eng(vecs)
    rep = provision.selftest_report("minilm", ["a", "b"], make_backend_fn=bad_npu)
    assert not rep["ok"] and rep["status"] == "mismatch"

    def no_npu(name, spec):
        if name == "npu":
            raise StackNotReadyError("missing kernels")
        return _Eng(vecs)
    rep = provision.selftest_report("minilm", ["a", "b"], make_backend_fn=no_npu)
    assert rep["ok"] and rep["status"] == "npu_unavailable"

    def no_cpu(name, spec):
        if name == "cpu":
            raise StackNotReadyError("no torch")
        return _Eng(vecs)
    rep = provision.selftest_report("minilm", ["a", "b"], make_backend_fn=no_cpu)
    assert rep["ok"] and rep["status"] == "cpu_unavailable"

    def neither(name, spec):
        raise StackNotReadyError("none")
    rep = provision.selftest_report("minilm", ["a", "b"], make_backend_fn=neither)
    assert not rep["ok"] and rep["status"] == "failed"


def test_cosine_zero_vector_is_zero():
    assert provision._cosine([0, 0], [1, 0]) == 0.0


# ─── CLI handlers ─────────────────────────────────────────────────────────

def _run(capsys, argv):
    try:
        rc = cli.main(argv)
    except SystemExit as e:
        rc = e.code
    cap = capsys.readouterr()
    return (0 if rc is None else rc), cap.out, cap.err


def test_cli_models_text_and_json(capsys, monkeypatch):
    rep = {"schema": "x", "cache": {"xdna_home": "/c", "gemms_root": "/g"},
           "models": [{"alias": "minilm", "npu": "bert384", "weights": "missing",
                       "kernels": "missing", "status": "needs_prepare",
                       "next_command": "xdna-embed prepare minilm"}]}
    monkeypatch.setattr(cli.provision, "models_report", lambda: rep)
    rc, out, _ = _run(capsys, ["models"])
    assert rc == 0 and "minilm" in out and "needs_prepare" in out
    rc, out, _ = _run(capsys, ["models", "--json"])
    assert rc == 0 and json.loads(out) == rep


def test_cli_prepare_success_error_and_json(capsys, monkeypatch):
    seen = []
    res = {"ok": True, "status": "ready", "changed": True, "alias": "minilm",
           "hf_id": "hf", "weights": {"status": "downloaded", "path": "/w"},
           "kernels": {"status": "downloaded", "path": "/k"},
           "downloaded": ["a"], "already_present": [], "next_command": "next"}
    def fake(model, **kw):
        seen.append((model, kw))
        return res
    monkeypatch.setattr(cli.provision, "prepare_model", fake)
    rc, out, _ = _run(capsys, ["prepare", "minilm"])
    assert rc == 0 and "downloaded" in out and "next" in out
    assert seen[-1] == ("minilm", {"compile_if_missing": False, "target": "aie2"})
    rc, out, _ = _run(capsys, ["prepare", "minilm", "--json"])
    assert rc == 0 and json.loads(out)["status"] == "ready"
    monkeypatch.setattr(cli.provision, "prepare_model",
                        lambda m, **kw: (_ for _ in ()).throw(
                            provision.ProvisionError("checksum mismatch")))
    rc, out, err = _run(capsys, ["prepare", "minilm"])
    assert rc == 1 and "checksum mismatch" in err
    fail = dict(res, ok=False, status="action_required", error="need compile",
                next_command="xdna-embed compile x", downloaded=[], already_present=[])
    monkeypatch.setattr(cli.provision, "prepare_model", lambda m, **kw: fail)
    rc, out, err = _run(capsys, ["prepare", "org/x"])
    assert rc == 1 and "need compile" in err and "compile x" in out


def test_cli_doctor_text_json_and_exit_code(capsys, monkeypatch):
    rep = {"schema": "x", "model": "minilm", "status": "model_artifacts_failure",
           "exit_code": 2, "checks": [
               {"id": "weights", "category": "model", "status": "FAIL",
                "detail": "missing", "hint": "run prepare",
                "next_command": "xdna-embed prepare minilm"}]}
    monkeypatch.setattr(cli.provision, "doctor_report", lambda m: rep)
    rc, out, _ = _run(capsys, ["doctor"])
    assert rc == 2 and "[FAIL]" in out and "run prepare" in out
    assert "next: xdna-embed prepare minilm" in out
    rc, out, _ = _run(capsys, ["doctor", "--json"])
    assert rc == 2 and json.loads(out) == rep


def test_cli_selftest_text_json_and_exit_code(capsys, monkeypatch):
    rep = {"alias": "minilm", "ok": False, "status": "mismatch", "cos_min": 0.5,
           "backends": {"cpu": {"available": True, "ms": 1.0, "shape": [2, 2]},
                        "npu": {"available": True, "ms": 2.0, "shape": [2, 2]}}}
    monkeypatch.setattr(cli.provision, "selftest_report", lambda m: rep)
    rc, out, _ = _run(capsys, ["selftest"])
    assert rc == 1 and "mismatch" in out and "cos(cpu, npu) min : 0.500000" in out
    rc, out, _ = _run(capsys, ["selftest", "--json"])
    assert rc == 1 and json.loads(out) == rep
    rep2 = dict(rep, ok=True, status="npu_unavailable",
                backends={"cpu": {"available": True, "ms": 1.0, "shape": [2, 2]},
                          "npu": {"available": False, "error": "no npu"}},
                cos_min=None)
    monkeypatch.setattr(cli.provision, "selftest_report", lambda m: rep2)
    rc, out, _ = _run(capsys, ["selftest"])
    assert rc == 0 and "unavailable — no npu" in out


def test_hf_store_imports_hf_hub_download_lazily(tmp_path, monkeypatch):
    import sys
    import types
    cached = tmp_path / "c.bin"
    cached.write_bytes(b"abc")
    fake = types.ModuleType("huggingface_hub")
    fake.hf_hub_download = lambda **kw: str(cached)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    store = provision.HuggingFaceStore()
    dest = tmp_path / "out" / "x.bin"
    store.fetch("r", "s", dest)
    assert dest.read_bytes() == b"abc"
    assert store._download is fake.hf_hub_download


def test_kernel_root_qwen_override_and_compiled_missing(cache, monkeypatch, tmp_path):
    monkeypatch.setenv("XDNA_QWEN_ROOT", str(tmp_path / "qwen-root"))
    assert provision._kernel_root(models.resolve("qwen3-0.6b")) == tmp_path / "qwen-root"
    monkeypatch.delenv("XDNA_QWEN_ROOT")
    spec = dataclasses.replace(models.resolve("minilm"), npu="no-such-family")
    assert provision._compiled_family_ready(spec) is False
    assert provision._kernels_present(dataclasses.replace(
        models.resolve("minilm"), npu=None)) == (provision.Path(), [])
    from engine.compile import geometry_from_config, write_manifest
    geom = geometry_from_config({
        "model_type": "bert", "hidden_size": 768, "intermediate_size": 3072,
        "num_attention_heads": 12, "num_hidden_layers": 12, "vocab_size": 30522,
        "max_position_embeddings": 512})
    root = tmp_path / "gemms-compiled"
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(root))
    write_manifest({
        "family": geom.family, "M": 4096, "batch": 64, "max_seq": 64,
        "hidden": geom.hidden, "intermediate": geom.intermediate,
        "shapes": [{"name": sh.name, "K": sh.K, "N": sh.N,
                    "xclbin": f"{sh.name}.xclbin",
                    "insts": f"{sh.name}.insts.bin",
                    "xclbin_bytes": 1, "insts_bytes": 1,
                    "xclbin_sha256": "0" * 64} for sh in geom.shapes],
        "models": [geom.model_entry("org/missing-kernels", "org/missing-kernels")],
    }, root / geom.family / "manifest.json")
    sp = dataclasses.replace(models.resolve("minilm"), npu=geom.family,
                             weights_dir=None)
    assert provision._compiled_family_ready(sp) is False
    assert provision._kernels_present(sp)[1] == ["manifest/kernels"]


def test_prepare_removes_stale_part_file(cache, monkeypatch):
    kernel_files = _fake_artifacts(monkeypatch)
    spec = models.resolve("minilm")
    _write_weights(cache, "minilm", spec)
    root = cache / "gemms" / "minilm-gemms-bf16-M4096"
    root.mkdir(parents=True)
    (root / "a.xclbin.part").write_bytes(b"stale")
    store = _store_for(spec, kernel_files)
    res = provision.prepare_model("minilm", store=store, xdna_gen="XDNA 1")
    assert res["ok"] and not (root / "a.xclbin.part").exists()


def test_prepare_compiled_family_missing_after_compile_is_error(cache, monkeypatch):
    from engine.compile import geometry_from_config, write_manifest
    geom = geometry_from_config({
        "model_type": "bert", "hidden_size": 768, "intermediate_size": 3072,
        "num_attention_heads": 12, "num_hidden_layers": 12, "vocab_size": 30522,
        "max_position_embeddings": 512})
    root = cache / "gemms-empty-compile"
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(root))
    write_manifest({
        "family": geom.family, "M": 4096, "batch": 64, "max_seq": 64,
        "hidden": geom.hidden, "intermediate": geom.intermediate,
        "shapes": [{"name": sh.name, "K": sh.K, "N": sh.N,
                    "xclbin": f"{sh.name}.xclbin",
                    "insts": f"{sh.name}.insts.bin",
                    "xclbin_bytes": 1, "insts_bytes": 1,
                    "xclbin_sha256": "0" * 64} for sh in geom.shapes],
        "models": [geom.model_entry("org/no-files", "org/no-files")],
    }, root / geom.family / "manifest.json")
    spec = models.resolve("org/no-files")
    _write_weights(cache, "org/no-files", spec)
    res = provision.prepare_model("org/no-files", compile_if_missing=True,
                                  compile_fn=lambda *a, **k: None, xdna_gen="XDNA 1")
    assert res["ok"] is False and res["kernels"]["status"] == "compile_failed"
    assert "kernel files are missing" in res["error"]


def test_prepare_default_compile_fn_is_used(cache, monkeypatch):
    import engine.compile as comp
    from engine.compile import geometry_from_config, write_manifest
    geom = geometry_from_config({
        "model_type": "bert", "hidden_size": 768, "intermediate_size": 3072,
        "num_attention_heads": 12, "num_hidden_layers": 12, "vocab_size": 30522,
        "max_position_embeddings": 512})
    root = cache / "gemms-default-compile"
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(root))
    write_manifest({
        "family": geom.family, "M": 4096, "batch": 64, "max_seq": 64,
        "hidden": geom.hidden, "intermediate": geom.intermediate,
        "shapes": [{"name": sh.name, "K": sh.K, "N": sh.N,
                    "xclbin": f"{sh.name}.xclbin",
                    "insts": f"{sh.name}.insts.bin",
                    "xclbin_bytes": 1, "insts_bytes": 1,
                    "xclbin_sha256": "0" * 64} for sh in geom.shapes],
        "models": [geom.model_entry("org/default-compile", "org/default-compile")],
    }, root / geom.family / "manifest.json")
    spec = models.resolve("org/default-compile")
    _write_weights(cache, "org/default-compile", spec)
    called = []
    def fake_compile(model, **kw):
        called.append((model, kw))
        for sh in geom.shapes:
            (root / geom.family / f"{sh.name}.xclbin").write_bytes(b"x")
            (root / geom.family / f"{sh.name}.insts.bin").write_bytes(b"x")
    monkeypatch.setattr(comp, "compile_model", fake_compile)
    res = provision.prepare_model("org/default-compile", compile_if_missing=True,
                                  xdna_gen="XDNA 1")
    assert res["ok"] and called and res["kernels"]["status"] == "compiled"


def test_has_pyxrt_real_and_selftest_default_factory(monkeypatch):
    assert provision._has_pyxrt() in (True, False)
    import engine.backends as backends
    monkeypatch.setattr(backends, "make_backend",
                        lambda name, spec: _Eng([[1.0, 0.0], [0.0, 1.0]]))
    rep = provision.selftest_report("minilm")
    assert rep["ok"] and rep["status"] == "ok"


# ─── registry-vs-config validation (#222) ──────────────────────────────────

def test_prepare_validates_downloaded_config_and_reports_checked(cache, monkeypatch):
    kernel_files = _fake_artifacts(monkeypatch)
    spec = models.resolve("minilm")
    store = _store_for(spec, kernel_files)
    res = provision.prepare_model("minilm", store=store, xdna_gen="XDNA 1")
    assert res["ok"] and res["config_checked"] is True


def test_prepare_config_mismatch_is_an_error_with_remediation(cache, monkeypatch):
    kernel_files = _fake_artifacts(monkeypatch)
    spec = models.resolve("minilm")
    weights = _weights_files(spec)
    weights[(spec.hf_id, "config.json")] = json.dumps({
        "model_type": "bert", "hidden_size": 768, "intermediate_size": 3072,
        "num_attention_heads": 12, "num_hidden_layers": 12,
        "vocab_size": 30522, "max_position_embeddings": 512,
    }).encode()
    store = _store_for(spec, kernel_files, weights=weights)
    res = provision.prepare_model("minilm", store=store, xdna_gen="XDNA 1")
    assert res["ok"] is False and res["status"] == "error"
    assert "bert-768-3072" in res["error"] and "bert-384-1536" in res["error"]
    assert res["config_checked"] is False
    assert "xdna-embed prepare -m minilm" in res["next_command"]
    assert "rm -rf" in res["next_command"]


def test_prepare_unparseable_config_is_an_error(cache, monkeypatch):
    kernel_files = _fake_artifacts(monkeypatch)
    spec = models.resolve("minilm")
    weights = _weights_files(spec)
    weights[(spec.hf_id, "config.json")] = b"not json at all"
    store = _store_for(spec, kernel_files, weights=weights)
    res = provision.prepare_model("minilm", store=store, xdna_gen="XDNA 1")
    assert res["ok"] is False and res["status"] == "error"
    assert "config.json" in res["error"]


def test_prepare_found_weights_without_config_skip_check_visibly(cache, monkeypatch):
    """Legacy found-weights layouts may lack config.json: the skip must be
    reported (`config_checked: false`), never silent."""
    kernel_files = _fake_artifacts(monkeypatch)
    spec = models.resolve("minilm")
    _write_weights(cache, "minilm", spec)
    store = _store_for(spec, kernel_files)
    res = provision.prepare_model("minilm", store=store, xdna_gen="XDNA 1")
    assert res["ok"] and res["config_checked"] is False


def test_prepare_qwen_decoder_config_parses_but_skips_geometry(cache, monkeypatch):
    kernel_files = {
        (provision.KERNEL_REPO, f"kernels/fake/{d}"): content
        for d, content in {"a.xclbin": b"qwen-x", "a.insts.txt": b"qwen-i"}.items()
    }
    items = []
    for dest, content in {"a.xclbin": b"qwen-x", "a.insts.txt": b"qwen-i"}.items():
        items.append((dest, f"kernels/fake/{dest}", len(content),
                      hashlib.sha256(content).hexdigest()))
    monkeypatch.setitem(provision.KERNEL_ARTIFACTS, "qwen", tuple(items))
    spec = models.resolve("qwen3-0.6b")
    store = _store_for(spec, kernel_files)
    res = provision.prepare_model("qwen3-0.6b", store=store, xdna_gen="XDNA 1")
    assert res["ok"] and res["config_checked"] is True


def test_cmd_prepare_prints_downloaded_and_present(capsys, monkeypatch):
    """(#227 coverage) the human output renders both download lists."""
    from engine import cli
    res = {"status": "ok", "changed": True, "ok": True, "alias": "minilm", "hf_id": "x", "family": "bert-384-1536",
           "weights": {"status": "present", "path": "/w"},
           "kernels": {"status": "present", "path": "/k"},
           "downloaded": ["config.json", "model.safetensors"],
           "already_present": ["tokenizer.json"],
           "next_command": "xdna-embed embed -m minilm"}
    monkeypatch.setattr(provision, "prepare_model", lambda *a, **k: res)
    with pytest.raises(SystemExit) as exc:
        cli.main(["prepare", "minilm"])
    out = capsys.readouterr().out
    assert exc.value.code == 0
    assert "downloaded : config.json, model.safetensors" in out
    assert "present    : tokenizer.json" in out
