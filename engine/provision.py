"""Model/kernel provisioning and engine diagnostics (#207).

The engine already knew how to run compiled families and download weights
lazily, but a user had to infer what was missing from three different
directories. This module is the boundary layer that names those facts once:

  * model status: weights, kernels, target compatibility, next action;
  * prepare: fetch missing weights/kernels into the XDG cache (or explicit
    legacy XDNA_HOME/XDNA_GEMM_ROOT overrides), verify hashes, be idempotent;
  * doctor: separate device-stack failures from model-artifact failures;
  * selftest: a tiny CPU-vs-NPU correctness/latency smoke check.

Artifacts are described by ArtifactSpec/ExpectedFile records. Tests inject a
local fake store; the default HuggingFaceStore resolves file digests from the
Hub tree API (LFS sha256, ordinary files git-blob sha1) and downloads through
_hf_hub_download. No frozen serve/ module is edited or imported here.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import models
from .models import ModelSpec, all_specs, resolve
from .npu_geometry import (
    HOST_KERNEL_TARGET,
    kernel_target_for_generation,
    kernel_target_problem,
    kernel_target_status,
    machine_generation,
)
from xdna_npu.errors import StackNotReadyError, XdnaToolkitError
from xdna_npu.validate import memlock_check

SCHEMA_MODELS = "xdna-embed-models/1"
SCHEMA_PREPARE = "xdna-embed-prepare/1"
SCHEMA_DOCTOR = "xdna-embed-doctor/1"
SCHEMA_SELFTEST = "xdna-embed-selftest/1"

DEFAULT_MODEL = "minilm"
KERNEL_REPO = "mrtib/phoenix-npu1-iron-kernels"
HF_API = "https://huggingface.co/api/models"
WT_MARK = "tests/fake-provision-store"

WEIGHT_FILES = (
    "config.json", "model.safetensors", "tokenizer.json",
    "tokenizer_config.json", "vocab.txt",
)

# Decoder (Qwen3) repos: no vocab.txt; vocab.json + merges.txt instead (#223).
QWEN_WEIGHT_FILES = (
    "config.json", "model.safetensors", "tokenizer.json",
    "tokenizer_config.json", "vocab.json", "merges.txt",
)

# Pinned from the reachable HuggingFace kernel repo layout (mrtib/...,
# kernels/minilm-gemms-bf16/M4096 and kernels/qwen-gemms-bf16). Dest names
# match what the frozen runtime reads under XDNA_GEMM_ROOT / XDNA_QWEN_ROOT.
_KERNEL_BERT384 = (
    ("qkvfused.xclbin", "kernels/minilm-gemms-bf16/M4096/qkvfused.xclbin",
     79680, "599063bccc46483b1069edc43f1fc62d1ab45a6f625a16fdd6e7d533b2174d48"),
    ("qkvfused.insts.txt", "kernels/minilm-gemms-bf16/M4096/qkvfused.insts.txt",
     10320, "dae15ba9a37326b97ce7584b99a1518d0813870356cb2a4478fe26b0d8dd60f1"),
    ("qkv.xclbin", "kernels/minilm-gemms-bf16/M4096/qkv.xclbin",
     79680, "b53565a12236645ea7d74e43f52c70f8437c87dcb417b78a6776f134061a509a"),
    ("qkv.insts.txt", "kernels/minilm-gemms-bf16/M4096/qkv.insts.txt",
     10320, "528c03eb5eb81e2196e6ecfb6fe81951c898d461a031d78e093f101770228d89"),
    ("ffn1.xclbin", "kernels/minilm-gemms-bf16/M4096/ffn1.xclbin",
     79680, "dac2839bbcfee7c777524722d652abc87b893fb8cfd0c0da72db26e3bfb98ea8"),
    ("ffn1.insts.txt", "kernels/minilm-gemms-bf16/M4096/ffn1.insts.txt",
     10320, "436e4bae6205c13ae759f01b61a54858627db6b284a73f0173d974b657fb60a2"),
    ("ffn2.xclbin", "kernels/minilm-gemms-bf16/M4096/ffn2.xclbin",
     74560, "e700aa46cdeccc90509d2ce4414b9abbf548e130edb8b91a9e95eac8e74f03c4"),
    ("ffn2.insts.txt", "kernels/minilm-gemms-bf16/M4096/ffn2.insts.txt",
     10320, "6862eb39e661a18ef6ab147f6a2254359fb7a80a393d7ab15db5f9b6719a531e"),
)
_KERNEL_QWEN = (
    ("qkv.xclbin", "kernels/qwen-gemms-bf16/qkv.xclbin",
     74560, "80f23505f43619891a60b42e09036fda51bd6ccb37bdfa0ccda7dd766c86e6c5"),
    ("qkv.insts.txt", "kernels/qwen-gemms-bf16/qkv.insts.txt",
     10320, "7d0715efb0ac0a83247105dc71f5308a62de7eb81dd39cac9d1f807f129e70a9"),
    ("o.xclbin", "kernels/qwen-gemms-bf16/o.xclbin",
     74560, "009b1bc367c521666a98bef79d1499a4bd9c7ee13122cd6bb8266ea68744d72f"),
    ("o.insts.txt", "kernels/qwen-gemms-bf16/o.insts.txt",
     10320, "f04e028bdbd4d8ed2d86ab059c662a0377d1d74d8f3ad992cd8b80329594f09e"),
    ("gate_up.xclbin", "kernels/qwen-gemms-bf16/gate_up.xclbin",
     74816, "a787608b66154d9faed004b8c0bf48ad56ceeaf83047e70ea0105197be0ece66"),
    ("gate_up.insts.txt", "kernels/qwen-gemms-bf16/gate_up.insts.txt",
     20624, "e02adc64f3dcfb6e7cff9707960ae10895046a587b4103018aef81abf5646387"),
    ("down.xclbin", "kernels/qwen-gemms-bf16/down.xclbin",
     74816, "6d34125fe0c02b82766b083d4e3873bf0a4b2b82a04b091839e301e93077fa95"),
    ("down.insts.txt", "kernels/qwen-gemms-bf16/down.insts.txt",
     20624, "7d8498cac62199e0ebda4455377f9443bc93e9ccc1a835a4d83ad66263cf433d"),
)
KERNEL_ARTIFACTS = {"bert384": _KERNEL_BERT384, "qwen": _KERNEL_QWEN,
                    # #223: the cross-encoder runs the SAME compiled kernels —
                    # one artifact set, same dest names, shared cache.
                    "qwen-rerank": _KERNEL_QWEN}


# A design/data error (bad store/hash/config) stays outside the machine/device
# taxonomy by ADR-0005; the alias keeps the module API readable without adding
# a parallel exception-class home (tests/test_errors.py#test_no_parallel_exception_homes).
ProvisionError = RuntimeError


@dataclass(frozen=True)
class ExpectedFile:
    sha256: str | None = None
    sha1: str | None = None
    size: int | None = None


@dataclass(frozen=True)
class ArtifactSpec:
    source: str
    dest: str
    expected: ExpectedFile


def _digest_file(path: Path, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    h = hashlib.sha1()
    h.update(b"blob " + str(len(data)).encode("ascii") + b"\0")
    h.update(data)
    return h.hexdigest()


def verify_file(path: Path, expected: ExpectedFile) -> str | None:
    """Return None if path matches expected, else a human-readable problem."""
    if not path.is_file():
        return f"missing: {path}"
    if expected.size is not None and path.stat().st_size != expected.size:
        return f"size {path.stat().st_size} != expected {expected.size}"
    if expected.sha256 is not None:
        got = _digest_file(path, "sha256")
        if got != expected.sha256:
            return f"sha256 {got} != expected {expected.sha256}"
    if expected.sha1 is not None:
        got = _git_blob_sha1(path)
        if got != expected.sha1:
            return f"sha1 {got} != expected {expected.sha1}"
    if expected.sha256 is None and expected.sha1 is None:
        return "no expected digest supplied"
    return None


class HuggingFaceStore:
    """Default artifact store: Hub tree metadata for digests + hub download."""

    def __init__(self, api_base: str = HF_API):
        self.api_base = api_base.rstrip("/")
        self._trees: dict[str, dict[str, dict]] = {}
        self._download = None

    def _tree(self, repo_id: str) -> dict[str, dict]:
        cache = getattr(self, "_trees", {})
        if repo_id in cache:
            return cache[repo_id]
        url = f"{self.api_base}/{repo_id}/tree/main?recursive=true"
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise ProvisionError(f"could not read HF tree for {repo_id}: {exc}") from exc
        tree = {entry["path"]: entry for entry in raw if entry.get("type") == "file"}
        cache[repo_id] = tree
        return tree

    def describe(self, repo_id: str, source: str) -> ExpectedFile:
        entry = self._tree(repo_id).get(source)
        if entry is None:
            raise ProvisionError(f"{repo_id} has no file {source!r}")
        lfs = entry.get("lfs") or {}
        if lfs.get("oid"):
            return ExpectedFile(sha256=lfs["oid"], size=entry.get("size"))
        if entry.get("oid"):
            return ExpectedFile(sha1=entry["oid"], size=entry.get("size"))
        raise ProvisionError(f"{repo_id}:{source} has no digest metadata")

    def fetch(self, repo_id: str, source: str, dest: Path) -> None:
        if self._download is None:
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as exc:
                raise ProvisionError(
                    "huggingface_hub is not installed; install the 'serve' extra") from exc
            self._download = hf_hub_download
        try:
            cached = Path(self._download(repo_id=repo_id, filename=source))
        except (OSError, RuntimeError) as exc:
            raise ProvisionError(f"download failed for {repo_id}:{source}: {exc}") from exc
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, dest)


def _spec_cache_dir(spec: ModelSpec) -> Path:
    if spec.weights_dir:
        return Path(spec.weights_dir)
    return Path(models.XDNA_HOME) / "weights" / spec.alias


def _hf_cache_dir(spec: ModelSpec) -> Path | None:
    root = Path(os.path.expanduser(  # noqa: PTH111 -- keeps the literal `~` when HOME is undeterminable (same hazard as engine/models.py)
        os.environ.get("HF_HOME", "~/.cache/huggingface"))) / "hub"
    repo = "models--" + spec.hf_id.replace("/", "--")
    pattern = f"{repo}/snapshots/*/model.safetensors"
    for candidate in sorted(root.glob(pattern)):
        return candidate.parent
    return None


def find_weights_path(spec: ModelSpec) -> Path | None:
    """Resolve weights already on disk (no network), matching the runtime precedence."""
    if spec.npu in ("qwen", "qwen-rerank"):
        env = os.environ.get("QWEN_WEIGHTS")
        if env and Path(env).expanduser().is_file():
            return Path(env).expanduser().parent
    env_key = "XDNA_WEIGHTS_" + spec.alias.upper().replace("-", "_")
    env = os.environ.get(env_key)
    if env and (Path(env).expanduser() / "model.safetensors").is_file():
        return Path(env).expanduser()
    for cand in (_spec_cache_dir(spec), Path(models.XDNA_HOME) / "weights" / spec.alias):
        if (cand / "model.safetensors").is_file():
            return cand
    return _hf_cache_dir(spec)


def _kernel_root(spec: ModelSpec) -> Path:
    if spec.npu == "bert384":
        return Path(models.gemms_root()) / "minilm-gemms-bf16-M4096"
    if spec.npu in ("qwen", "qwen-rerank"):
        override = os.environ.get("XDNA_QWEN_ROOT")
        if override:
            return Path(override)
        return Path(models.XDNA_HOME) / "iron" / "gemms" / "qwen-gemms-bf16"
    from .compile import family_dir
    return family_dir(spec.npu)


def _compiled_family_ready(spec: ModelSpec) -> bool:
    from .compile import read_family_manifest
    manifest = read_family_manifest(spec.npu)
    if not manifest:
        return False
    d = Path(manifest["dir"])
    return all((d / s["xclbin"]).is_file() and (d / s["insts"]).is_file()
               for s in manifest["shapes"])


def _kernels_present(spec: ModelSpec) -> tuple[Path, list[str]]:
    """Return (root, missing filenames) for a model's compiled family."""
    if spec.npu in KERNEL_ARTIFACTS:
        root = _kernel_root(spec)
        missing = []
        for dest, _src, size, sha in KERNEL_ARTIFACTS[spec.npu]:
            if verify_file(root / dest, ExpectedFile(sha256=sha, size=size)) is not None:
                missing.append(dest)
        return root, missing
    if spec.npu is None:
        return Path(), []
    return _kernel_root(spec), [] if _compiled_family_ready(spec) else ["manifest/kernels"]


def model_status(alias: str, *, xdna_gen: str | None = None) -> dict:
    spec = resolve(alias)
    weights = find_weights_path(spec)
    if spec.npu is None:
        return {
            "alias": spec.alias, "hf_id": spec.hf_id, "dim": spec.dim,
            "pooling": spec.pooling, "npu": None, "weights": "not-managed",
            "weights_path": str(weights) if weights else None,
            "kernels": "not-required", "kernel_path": None,
            "target": None, "status": "cpu_only",
            "next_command": f"xdna-embed embed -m {spec.alias} -b cpu \"hello\"",
        }
    root, missing = _kernels_present(spec)
    gen = xdna_gen if xdna_gen is not None else None
    target = HOST_KERNEL_TARGET
    problem = kernel_target_problem(target, gen) if gen is not None else None
    weights_state = "ready" if weights else "missing"
    kernels_state = "ready" if not missing else "missing"
    if weights_state == "missing" and kernels_state == "missing":
        status = "needs_prepare"
    elif weights_state == "missing":
        status = "missing_weights"
    elif kernels_state == "missing":
        status = "missing_kernels"
    elif problem:
        status = "target_mismatch"
    else:
        status = "ready"
    if status == "ready":
        next_command = f"xdna-embed embed -m {spec.alias} -b npu \"hello\""
    elif status == "target_mismatch":
        want = kernel_target_for_generation(gen) or HOST_KERNEL_TARGET
        next_command = f"xdna-embed compile {spec.hf_id} --alias {spec.alias} --target {want}"
    else:
        next_command = f"xdna-embed prepare {spec.alias}"
    return {
        "alias": spec.alias, "hf_id": spec.hf_id, "dim": spec.dim,
        "pooling": spec.pooling, "npu": spec.npu,
        "weights": weights_state,
        "weights_path": str(weights) if weights else None,
        "kernels": kernels_state,
        "kernel_path": str(root),
        "target": target,
        "target_compatible": problem is None,
        "status": status,
        "next_command": next_command,
    }


def models_report(*, xdna_gen: str | None = None) -> dict:
    gen = machine_generation() if xdna_gen is None else xdna_gen
    return {
        "schema": SCHEMA_MODELS,
        "cache": {"xdna_home": models.XDNA_HOME, "gemms_root": models.gemms_root()},
        "models": [model_status(alias, xdna_gen=gen) for alias in all_specs()],
    }


def _ensure_artifact(store, repo_id: str, artifact: ArtifactSpec, dest_dir: Path,
                     expected: ExpectedFile) -> tuple[str, str]:
    dest = dest_dir / artifact.dest
    # Ask the store for metadata only when the caller did not pin a digest;
    # kernel artifacts carry their own sha256/size, weights rely on Hub metadata.
    if expected.sha256 is None and expected.sha1 is None:
        expected = store.describe(repo_id, artifact.source)
    existed = dest.exists()
    problem = verify_file(dest, expected)
    if problem is None:
        return "present", dest
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    if tmp.exists():
        tmp.unlink()
    store.fetch(repo_id, artifact.source, tmp)
    problem = verify_file(tmp, expected)
    if problem is not None:
        tmp.unlink(missing_ok=True)
        raise ProvisionError(
            f"checksum mismatch for {artifact.source}: {problem}")
    tmp.replace(dest)
    return ("repaired" if existed else "downloaded"), dest


def _weight_files_for(spec: ModelSpec) -> tuple[str, ...]:
    """Per-family weight file set (#223).

    The decoder (Qwen) repos carry `vocab.json` + `merges.txt` and NO
    `vocab.txt` — downloading the BERT set against them 404s on the live Hub
    (a fake store in tests never surfaced this). Decoder adapters are the ones
    `ADAPTER_FAMILIES` maps to None; every other adapter is BERT-layout.
    """
    from .compile import ADAPTER_FAMILIES
    if ADAPTER_FAMILIES.get(spec.npu, spec.npu) is None:
        return QWEN_WEIGHT_FILES
    return WEIGHT_FILES


def _download_weights(spec: ModelSpec, store, target_dir: Path) -> tuple[list[str], list[str]]:
    downloaded, present = [], []
    for filename in _weight_files_for(spec):
        art = ArtifactSpec(filename, filename, ExpectedFile())
        state, _ = _ensure_artifact(store, spec.hf_id, art, target_dir, ExpectedFile())
        (present if state == "present" else downloaded).append(filename)
    return downloaded, present


def _download_kernels(spec: ModelSpec, store) -> tuple[str, list[str], list[str], Path]:
    root, _missing = _kernels_present(spec)
    downloaded, present = [], []
    for dest, source, size, sha in KERNEL_ARTIFACTS[spec.npu]:
        art = ArtifactSpec(source, dest, ExpectedFile(sha256=sha, size=size))
        state, _ = _ensure_artifact(store, KERNEL_REPO, art, root, art.expected)
        (present if state == "present" else downloaded).append(dest)
    return root, downloaded, present, root


def prepare_model(alias: str, *, store=None, compile_if_missing: bool = False,
                  target: str = HOST_KERNEL_TARGET, xdna_gen: str | None = None,
                  compile_fn=None) -> dict:
    """Ensure a model's weights and compiled kernels exist, verifying hashes.

    Weights are additionally checked against the registry claim (#222): when
    the weights dir carries a `config.json`, `validate_registered_geometry`
    must accept it -- a registry entry whose config says another geometry
    (hidden size, head count, FFN width) is an error result, not a silent
    embed of garbage. `config_checked` reports whether that check RAN, so a
    skip (found-weights layouts without a config) is visible, never implicit.
    """
    spec = resolve(alias)
    if spec.npu is None:
        return {
            "schema": SCHEMA_PREPARE, "alias": spec.alias, "hf_id": spec.hf_id,
            "ok": True, "status": "cpu_only", "changed": False,
            "weights": {"status": "not-managed", "path": None},
            "kernels": {"status": "not-required", "path": None},
            "downloaded": [], "already_present": [],
            "config_checked": False,
            "next_command": f"xdna-embed embed -m {spec.alias} -b cpu \"hello\"",
        }
    store = store or HuggingFaceStore()
    changed = False
    downloaded: list[str] = []
    present: list[str] = []

    weights_path = find_weights_path(spec)
    if weights_path is None:
        target_dir = _spec_cache_dir(spec)
        d, p = _download_weights(spec, store, target_dir)
        downloaded += d
        present += p
        weights_path = target_dir
        changed = changed or bool(d)
        weights_status = "downloaded" if d else "ready"
    else:
        weights_status = "ready"
    kernel_root = _kernel_root(spec)

    def _config_error(msg: str) -> dict:
        return {
            "schema": SCHEMA_PREPARE, "alias": spec.alias, "hf_id": spec.hf_id,
            "ok": False, "status": "error", "changed": changed,
            "weights": {"status": weights_status, "path": str(weights_path)},
            "kernels": {"status": "not-checked", "path": str(kernel_root)},
            "downloaded": downloaded, "already_present": present,
            "config_checked": False, "error": msg,
            "next_command": (
                f"rm -rf '{weights_path}' && xdna-embed prepare -m {spec.alias}"),
        }

    config_checked = False
    cfg_file = Path(weights_path) / "config.json"
    if cfg_file.is_file():
        from .compile import validate_registered_geometry
        try:
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return _config_error(
                f"{cfg_file}: not valid JSON ({exc}) -- cannot validate the "
                f"registry claim against the downloaded config")
        try:
            validate_registered_geometry(spec, cfg)
        except ValueError as exc:
            return _config_error(str(exc))
        config_checked = True

    kernel_status = "ready"
    if spec.npu in KERNEL_ARTIFACTS:
        root, missing = _kernels_present(spec)
        if missing:
            root, d, p, _ = _download_kernels(spec, store)
            downloaded += d
            present += p
            kernel_root = root
            changed = changed or bool(d)
            kernel_status = "downloaded" if d else "ready"
        else:
            kernel_root = root
    elif not _compiled_family_ready(spec):
        if compile_if_missing:
            if compile_fn is None:
                from .compile import compile_model
                compile_fn = compile_model
            try:
                compile_fn(spec.hf_id, alias=spec.alias, target=target)
            except (XdnaToolkitError, ValueError) as exc:
                return {
                    "schema": SCHEMA_PREPARE, "alias": spec.alias, "hf_id": spec.hf_id,
                    "ok": False, "status": "error", "changed": changed,
                    "weights": {"status": weights_status, "path": str(weights_path)},
                    "kernels": {"status": "compile_failed", "path": str(kernel_root)},
                    "error": str(exc), "downloaded": downloaded,
                    "already_present": present,
                    "next_command": f"xdna-embed compile {spec.hf_id} --alias {spec.alias}",
                }
            if not _compiled_family_ready(spec):
                return {
                    "schema": SCHEMA_PREPARE, "alias": spec.alias, "hf_id": spec.hf_id,
                    "ok": False, "status": "error", "changed": changed,
                    "weights": {"status": weights_status, "path": str(weights_path)},
                    "kernels": {"status": "compile_failed", "path": str(kernel_root)},
                    "error": "compile finished but kernel files are missing",
                    "downloaded": downloaded, "already_present": present,
                    "next_command": f"xdna-embed compile {spec.hf_id} --alias {spec.alias}",
                }
            kernel_root = _kernel_root(spec)
            kernel_status = "compiled"
            changed = True
        else:
            return {
                "schema": SCHEMA_PREPARE, "alias": spec.alias, "hf_id": spec.hf_id,
                "ok": False, "status": "action_required", "changed": changed,
                "weights": {"status": weights_status, "path": str(weights_path)},
                "kernels": {"status": "missing", "path": str(kernel_root)},
                "downloaded": downloaded, "already_present": present,
                "next_command": (
                    f"xdna-embed compile {spec.hf_id} --alias {spec.alias} "
                    f"--target {target}"),
            }
    gen = machine_generation() if xdna_gen is None else xdna_gen
    problem = kernel_target_problem(target, gen) if gen is not None else None
    return {
        "schema": SCHEMA_PREPARE, "alias": spec.alias, "hf_id": spec.hf_id,
        "ok": True, "status": "ready", "changed": changed,
        "weights": {"status": weights_status, "path": str(weights_path)},
        "kernels": {"status": kernel_status, "path": str(kernel_root)},
        "downloaded": downloaded, "already_present": present,
        "config_checked": config_checked,
        "target": target, "target_compatible": problem is None,
        "next_command": f"xdna-embed embed -m {spec.alias} -b npu \"hello\"",
    }


def _has_pyxrt() -> bool:
    return importlib.util.find_spec("pyxrt") is not None


def _check(cid: str, category: str, status: str, detail: str,
           hint: str = "", next_command: str = "") -> dict:
    return {"id": cid, "category": category, "status": status,
            "detail": detail, "hint": hint, "next_command": next_command}


def doctor_report(model: str = DEFAULT_MODEL, *, xdna_gen: str | None = None) -> dict:
    """Separate device-stack checks from model-artifact checks."""
    from .backends import npu_available, npu_device_node
    checks: list[dict] = []
    node = npu_device_node()
    device_ok = bool(npu_available())
    checks.append(_check(
        "device", "device", "PASS" if device_ok else "FAIL",
        f"{node} accessible" if device_ok else "no accessible amdxdna device node",
        "" if device_ok else "check the driver/device node; run `xdna-npu setup`",
        "" if device_ok else "xdna-npu setup"))
    ml = memlock_check()
    checks.append(_check(
        "memlock", "device",
        {"PASS": "PASS", "WARN": "WARN", "FAIL": "FAIL"}[ml.status.value],
        ml.detail, ml.hint, "" if ml.status.value == "PASS" else "xdna-npu setup"))
    xrt = bool(shutil.which("xrt-smi"))
    pyxrt = _has_pyxrt()
    if xrt and pyxrt:
        checks.append(_check("xrt_pyxrt", "device", "PASS",
                             "xrt-smi on PATH and pyxrt importable"))
    else:
        missing = []
        if not xrt:
            missing.append("xrt-smi")
        if not pyxrt:
            missing.append("pyxrt")
        checks.append(_check(
            "xrt_pyxrt", "device", "FAIL",
            "missing " + ", ".join(missing),
            "install a matched XRT/pyxrt stack or use the container-local stack",
            "./containers/npu-stack/run.sh"))
    from .compile import find_toolchain
    try:
        find_toolchain()
        checks.append(_check("mlir_aie", "device", "PASS",
                             "IRON/AIE compile toolchain found"))
    except StackNotReadyError as exc:
        checks.append(_check(
            "mlir_aie", "device", "WARN", str(exc),
            "only needed to compile new shapes; published families need no compiler"))
    spec = resolve(model)
    if spec.npu is None:
        checks.append(_check(
            "model_resolution", "model", "FAIL",
            f"{model!r} resolves as CPU-only (no compiled NPU family)",
            "compile a BERT-class encoder or use a registered alias",
            f"xdna-embed compile {model}"))
    else:
        checks.append(_check(
            "model_resolution", "model", "PASS",
            f"{spec.alias} -> {spec.hf_id} (family {spec.npu})"))
    gen = machine_generation() if xdna_gen is None else xdna_gen
    if spec.npu in ("bert384", "qwen"):
        target = HOST_KERNEL_TARGET
        problem = kernel_target_problem(target, gen) if gen is not None else None
        if problem:
            want = kernel_target_for_generation(gen) or HOST_KERNEL_TARGET
            checks.append(_check(
                "kernel_target", "device", "FAIL", problem,
                "compile kernels for this NPU generation",
                f"xdna-embed compile {spec.hf_id} --alias {spec.alias} --target {want}"))
        else:
            checks.append(_check(
                "kernel_target", "device", "PASS",
                kernel_target_status(gen)))
    if spec.npu is not None:
        ms = model_status(model, xdna_gen=gen)
        if ms["weights"] != "ready":
            checks.append(_check(
                "weights", "model", "FAIL",
                f"weights missing for {spec.alias} ({spec.hf_id})",
                "fetch model weights into the engine cache",
                f"xdna-embed prepare {spec.alias}"))
        else:
            checks.append(_check("weights", "model", "PASS",
                                 f"weights found at {ms['weights_path']}"))
        if ms["kernels"] != "ready":
            cmd = (f"xdna-embed prepare {spec.alias}"
                   if spec.npu in KERNEL_ARTIFACTS
                   else f"xdna-embed compile {spec.hf_id} --alias {spec.alias}")
            checks.append(_check(
                "kernels", "model", "FAIL",
                f"compiled kernels missing for {spec.alias} ({ms['kernel_path']})",
                "prepare the published family or compile the model", cmd))
        else:
            checks.append(_check("kernels", "model", "PASS",
                                 f"kernels found at {ms['kernel_path']}"))
    device_failed = any(c["category"] == "device" and c["status"] == "FAIL" for c in checks)
    model_failed = any(c["category"] == "model" and c["status"] == "FAIL" for c in checks)
    if device_failed:
        exit_code, status = 1, "device_stack_failure"
    elif model_failed:
        exit_code, status = 2, "model_artifacts_failure"
    else:
        exit_code, status = 0, "ok"
    return {"schema": SCHEMA_DOCTOR, "model": model, "status": status,
            "exit_code": exit_code, "checks": checks}


def _cosine(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a.ravel(), b.ravel()) / denom)


def selftest_report(alias: str = DEFAULT_MODEL, texts: list[str] | None = None,
                    *, make_backend_fn=None) -> dict:
    """Run a tiny CPU-vs-NPU smoke check; only imports backends lazily."""
    if make_backend_fn is None:
        from .backends import make_backend as make_backend_fn
    texts = list(texts or ["a dog runs in the park", "the stock market fell"])
    spec = resolve(alias)
    results: dict[str, dict] = {}
    vecs: dict[str, np.ndarray] = {}
    for name in ("cpu", "npu"):
        try:
            eng = make_backend_fn(name, spec)
            t0 = time.perf_counter()
            out = np.asarray(eng.embed(texts))
            ms = (time.perf_counter() - t0) * 1000.0
            vecs[name] = out
            results[name] = {"available": True, "ms": round(ms, 3),
                             "shape": list(out.shape)}
        except (XdnaToolkitError, ValueError) as exc:
            results[name] = {"available": False, "error": str(exc)}
    cos_min = None
    if "cpu" in vecs and "npu" in vecs:
        cos_min = min(_cosine(a, b) for a, b in zip(vecs["cpu"], vecs["npu"]))
        ok = cos_min >= 0.99
        status = "ok" if ok else "mismatch"
    elif "cpu" in vecs:
        ok, status = True, "npu_unavailable"
    elif "npu" in vecs:
        ok, status = True, "cpu_unavailable"
    else:
        ok, status = False, "failed"
    return {"schema": SCHEMA_SELFTEST, "alias": spec.alias, "ok": ok,
            "status": status, "cos_min": cos_min, "backends": results}
