"""`xdna-embed compile <model>` -- turn a BERT-class encoder into NPU kernels (#175).

The NPU is not a universal JIT: a Linear runs on-device only at a shape that
has a compiled bf16 GEMM xclbin. Adding a model used to mean running the IRON
build scripts by hand, writing a family factory and editing `engine/models.py`
(whose docstrings advertised `xdna-embed compile <alias>` with no such command).
This module is that command's engine:

    config.json -> BertGeometry (shape extraction; pure data)
                -> whole_array MLIR -> Peano clang++ -> aiecc (xclbin + insts)
                -> manifest.json (the one record the runtime reads)
                -> registered alias, NPU-ready in `xdna-embed list`

The manifest is the contract between the compiler and the runtime
(`engine/npu_bert.py`). It is keyed per SHAPE FAMILY (`bert-<hidden>-<intermediate>`):
GEMM kernels depend only on the four Linear (K, N) shapes, so models that share
them share one compiled kernel set, exactly like the published `bert384` family.
The per-model facts the forward needs (pooling, n_heads, n_layers) live in the
manifest's `models` entries instead.

Error taxonomy (ADR-0005): a config that cannot be compiled is a `ValueError`
(user input / design error, never swallowed); a machine whose toolchain is
missing or cannot complete a build step is a `StackNotReadyError` (the same
category `export_model.py` gives an export stack that cannot do its job).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from xdna_npu.errors import StackNotReadyError
from xdna_npu.timeouts import COMPILE_TIMEOUT

from .models import REGISTRY, XDNA_HOME, ModelSpec, gemms_root
from .npu_geometry import (HOST_KERNEL_TARGET, KERNEL_TARGETS,
                           NPU_COMPILED_M, NPU_MAX_SEQ)

MANIFEST_NAME = "manifest.json"
MANIFEST_SCHEMA = 1

POOLINGS = ("mean", "cls", "last_token")

# BERT-class encoders whose checkpoint keys follow the BERT layout the generic
# forward reads (`embeddings.*`, `encoder.layer.N.attention.self.{query,key,value}`,
# `encoder.layer.N.output.dense`). Anything else is refused by
# `geometry_from_config` with the supported list in the message.
BERT_MODEL_TYPES = ("bert", "electra", "roberta", "xlm-roberta", "camembert",
                    "clip_text_model")  # CLIP text: BERT layout, causal (##225)

# Per-model head/activation/attention extras a config may carry into the
# family manifest's model entries (#225). Validated, not trusted.
ACTIVATIONS = ("gelu", "quickgelu", "geglu")  # quickgelu = x*sigmoid(1.702x), CLIP's op; geglu = gelu(gated)*non_gated (jina-v2, #227)

# The whole_array bf16 GEMM geometry the compiler emits -- the published
# minilm/qwen recipe (tile dims 64x64x32 over 4 AIE columns, M=4096 rows =
# batch 64 x seq 64). Templates: the frozen serve/bf16_backend.py shape table
# and iron/results/npu-capability-coverage.md Sec.10.
TILE_M, TILE_K, TILE_N, N_AIE_COLS = 64, 64, 32, 4

_MANIFEST_SHAPE_KEYS = ("name", "K", "N", "xclbin", "insts",
                        "xclbin_bytes", "insts_bytes", "xclbin_sha256")


@dataclass(frozen=True)
class GemmShape:
    """One compiled bf16 GEMM: the artifact stem and its (K, N) shape."""
    name: str
    K: int
    N: int


@dataclass(frozen=True)
class BertGeometry:
    """Everything the compiler needs to know about a BERT-class encoder."""
    hidden: int
    intermediate: int
    n_heads: int
    n_layers: int
    vocab: int
    max_seq: int
    pooling: str
    geglu: bool = False   # feed_forward_type=geglu (#227): ffn1 emits 2*inter

    @property
    def family(self) -> str:
        """Shape family id; also the ModelSpec.npu adapter name.

        The second number is the ffn1 OUTPUT width (2*intermediate for a
        geglu model, #227) so a gated FFN never shares a family id — or
        xclbins — with the same-width plain-GELU encoder (#224).
        """
        f = self.intermediate * (2 if self.geglu else 1)
        return f"bert-{self.hidden}-{f}"

    @property
    def shapes(self) -> tuple[GemmShape, ...]:
        """The four Linear GEMM shapes of a BERT layer, in artifact-name order.

        `qkvfused` is the fused Q/K/V projection (hidden -> 3*hidden), `o` the
        attention output (hidden -> hidden), `ffn1`/`ffn2` the feed-forward pair.
        """
        h, f = self.hidden, self.intermediate
        n = 2 * f if self.geglu else f
        return (
            GemmShape("qkvfused", h, 3 * h),
            GemmShape("o", h, h),
            GemmShape("ffn1", h, n),
            GemmShape("ffn2", f, h),
        )

    def model_entry(self, alias: str, hf_id: str, *, causal: bool = False,
                    activation: str = "gelu", norm_order: str = "post",
                    alibi: bool = False, max_seq: int | None = None) -> dict:
        """The per-model manifest record (everything family-level state lacks)."""
        return {"alias": alias, "hf_id": hf_id, "pooling": self.pooling,
                "n_heads": self.n_heads, "n_layers": self.n_layers,
                "vocab": self.vocab, "causal": causal, "activation": activation,
                "norm_order": norm_order, "alibi": alibi,
                "max_seq": max_seq if max_seq is not None else self.max_seq}


@dataclass(frozen=True)
class IronToolchain:
    """Resolved paths of the IRON/AIE compile tools (all absolute)."""
    aiecc: str
    clang: str
    mlir_aie: str       # mlir-aie checkout (whole_array.py + aie_kernels)
    mlir_aie_dir: str   # the mlir_aie WHEEL (include/aie_api)


@dataclass(frozen=True)
class CompileResult:
    alias: str
    family: str
    manifest_path: str
    shapes: tuple[dict, ...]
    reused: bool


def geometry_from_config(config: Mapping, *, pooling: str | None = None,
                         max_seq: int | None = None) -> BertGeometry:
    """Extract the compiled-NPU geometry from a HF `config.json` dict.

    Pure data in, data out -- no network, no filesystem, no device. Raises
    `ValueError` naming the violated fact when the model cannot be compiled
    (wrong architecture, a geometry the whole_array tiles cannot cover, a
    sequence length the compiled M cannot split).

    (#227) `max_seq` is the host-side padding split this compile is for
    (default NPU_MAX_SEQ); the kernels are strict in M only, so any seq that
    divides M is valid and needs no new kernels. `feed_forward_type=geglu`
    doubles the ffn1 output width (gated half + non-gated half, jina-v2).
    """
    if not isinstance(config, Mapping):
        raise ValueError("config must be a mapping (the parsed config.json)")
    pooling = pooling or "mean"
    if pooling not in POOLINGS:
        raise ValueError(f"unknown pooling '{pooling}' (choose from {', '.join(POOLINGS)})")
    mtype = config.get("model_type")
    if mtype is not None and mtype not in BERT_MODEL_TYPES:
        raise ValueError(
            f"model_type '{mtype}' is not a BERT-class encoder; compiled NPU "
            f"models support {', '.join(BERT_MODEL_TYPES)} (BERT weight layout)")
    required = ("hidden_size", "intermediate_size", "num_attention_heads",
                "num_hidden_layers", "vocab_size", "max_position_embeddings")
    missing = [k for k in required if k not in config]
    if missing:
        raise ValueError(
            f"config is missing {', '.join(missing)} -- not a BERT-class encoder config")
    vals = {k: int(config[k]) for k in required}
    for k, v in vals.items():
        if v <= 0:
            raise ValueError(f"config {k}={v} must be positive")
    hidden = vals["hidden_size"]
    n_heads = vals["num_attention_heads"]
    if hidden % n_heads:
        raise ValueError(
            f"hidden_size={hidden} is not divisible by num_attention_heads={n_heads}")
    max_pos = vals["max_position_embeddings"]
    seq = NPU_MAX_SEQ if max_seq is None else int(max_seq)
    if seq < 1 or NPU_COMPILED_M % seq:
        raise ValueError(
            f"max_seq={seq} does not divide the compiled M={NPU_COMPILED_M}: "
            f"a forward pads batch x seq to M, so seq must divide it (default "
            f"{NPU_MAX_SEQ})")
    if max_pos < seq:
        raise ValueError(
            f"max_position_embeddings={max_pos} < max_seq={seq}: the compiled "
            f"NPU geometry is M={NPU_COMPILED_M} rows = batch {NPU_COMPILED_M // seq} "
            f"x seq {seq}")
    geglu = config.get("feed_forward_type") == "geglu"
    geom = BertGeometry(
        hidden=hidden, intermediate=vals["intermediate_size"], n_heads=n_heads,
        n_layers=vals["num_hidden_layers"], vocab=vals["vocab_size"],
        max_seq=seq, pooling=pooling, geglu=geglu)
    _check_tiles(geom)
    return geom


def _check_tiles(geom: BertGeometry) -> None:
    """Reject shapes the whole_array tiles cannot represent (device-free gate).

    whole_array.py asserts these at emit time with a generic message; checking
    them here names the GEMM and the constraint before any tool runs.
    """
    if NPU_COMPILED_M % (TILE_M * 4) != 0:
        raise RuntimeError(
            f"compiled M={NPU_COMPILED_M} is not a multiple of the "
            f"{TILE_M}-row tile over 4 AIE rows")
    for s in geom.shapes:
        if s.K % TILE_K:
            raise ValueError(
                f"GEMM {s.name} K={s.K} is not a multiple of the Peano tile k={TILE_K}")
        if s.N % (TILE_N * N_AIE_COLS):
            raise ValueError(
                f"GEMM {s.name} N={s.N} is not a multiple of the {N_AIE_COLS} AIE "
                f"columns x tile n={TILE_N} ({TILE_N * N_AIE_COLS})")


# Hand-written adapter name -> the published family id it serves
# (`BertGeometry.family`). One home for the mapping the registry's `npu`
# field implies (#222): a registered model is validated against the FAMILY
# its adapter runs, not just against "some BERT". `qwen` is a decoder
# (RMSNorm/GQA/SwiGLU) -- it has no BERT geometry, records None here to stay
# explicit, and is checked at weight-load time by the frozen `qwen_backend`.
ADAPTER_FAMILIES: dict[str, str | None] = {
    "bert384": "bert-384-1536",
    "qwen": None,
    # #223: the cross-encoder shares the qwen decoder kernels; its geometry is
    # checked at weight-load time like the embedding model's.
    "qwen-rerank": None,
}

# The frozen `serve/forward_bf16.py#build_bf16_model` pins n_heads=12 at
# hidden 384 (its published record): a registered bert384 model whose config
# says otherwise would load fine and compute garbage, so the pin is enforced
# by data here, not by an assert far from the cause.
ADAPTER_HEAD_PINS: dict[str, int] = {"bert384": 12}


def validate_registered_geometry(spec, config: Mapping):
    """A registered NPU model vs its own HF `config.json` (#222).

    The registry entry is a claim; the downloaded config is the evidence.
    Raises `ValueError` naming the violated fact when the model cannot run on
    the adapter its registry entry names. Adapter-to-family resolution:
    hand-written adapters via `ADAPTER_FAMILIES`, any other adapter name IS a
    compiled family id (engine/backends.py#_family_for resolves it from the
    gemms-root manifest). BERT-layout families go through
    `geometry_from_config` (architecture, shape divisibility, compiled seq);
    the qwen decoder family validates at weight-load time, so this returns
    None for it. Pooling is a sentence-transformers choice no encoder config
    records -- its NAME is validated, its value is accepted as claimed.
    """
    family = ADAPTER_FAMILIES.get(spec.npu, spec.npu)
    if family is None:  # decoder family: weight-load-time checks own it
        return None
    geom = geometry_from_config(config, pooling=spec.pooling,
                                max_seq=spec.max_seq)
    if geom.family != family:
        raise ValueError(
            f"{spec.hf_id}: config compiles to family '{geom.family}' "
            f"(hidden {geom.hidden}, FFN {geom.intermediate}) but the NPU "
            f"adapter '{spec.npu}' serves family '{family}'")
    if spec.dim != geom.hidden:
        raise ValueError(
            f"{spec.hf_id}: registry dim={spec.dim} != config "
            f"hidden_size={geom.hidden}")
    pin = ADAPTER_HEAD_PINS.get(spec.npu)
    if pin is not None and geom.n_heads != pin:
        raise ValueError(
            f"{spec.hf_id}: config num_attention_heads={geom.n_heads}, but "
            f"the '{spec.npu}' forward runs {pin} heads at hidden "
            f"{geom.hidden} (frozen serve/forward_bf16.py)")
    # (#227) seq is validated inside geometry_from_config: it must divide the
    # compiled M and fit the model's own max_position_embeddings. The alibi
    # flag must agree between config and the compiled manifest entry, or the
    # scores bias is wrong.
    cfg_alibi = config.get("position_embedding_type") == "alibi"
    if cfg_alibi != _manifest_alibi(family, spec.alias):
        raise ValueError(
            f"{spec.hf_id}: config position_embedding_type="
            f"{config.get('position_embedding_type')!r} disagrees with the "
            f"compiled manifest entry for '{spec.alias}' (alibi={not cfg_alibi}); "
            "the scores bias would be wrong -- recompile with `xdna-embed compile`")
    return geom


def _manifest_alibi(family: str, alias: str) -> bool:
    """The alibi flag a compiled family manifest carries for `alias` (False when
    the family/entry is absent -- static-registry adapters own their bias)."""
    mp = manifest_path_for(family)
    if not mp.exists():
        return False
    for m in read_manifest(mp).get("models", []):
        if m.get("alias") == alias:
            return bool(m.get("alibi", False))
    return False


def read_config(model: str) -> dict:
    """The model's HF `config.json` as a dict: local directory or the HF hub."""
    path = Path(model)
    if path.is_dir():
        return json.loads((path / "config.json").read_text(encoding="utf-8"))
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise StackNotReadyError(
            "huggingface_hub is not installed; install the 'serve' extras or "
            "pass a local model directory") from exc
    cfg_path = hf_hub_download(repo_id=model, filename="config.json")
    return json.loads(Path(cfg_path).read_text(encoding="utf-8"))


# ─── toolchain ───────────────────────────────────────────────────────────────

def find_toolchain() -> IronToolchain:
    """Resolve the IRON/AIE compile toolchain; name every missing piece at once.

    Mirrors the env contract of `iron/designs/build_*.sh` (XDNA_HOME / MLIR_AIE
    / PEANO_INSTALL_DIR / MLIR_AIE_DIR) and adds the check the shell scripts
    leave implicit: the emitter's Python package (`aie`, from the mlir-aie
    wheel) must be importable by the interpreter running the compiler.
    """
    missing = []
    aiecc = shutil.which("aiecc")
    if not aiecc:
        missing.append("aiecc (put the mlir-aie bin dir -- or the venv that has it -- on PATH)")
    peano = os.environ.get("PEANO_INSTALL_DIR")
    clang = Path(peano) / "bin" / "clang++" if peano else None
    if clang is None or not os.access(clang, os.X_OK):
        missing.append("Peano clang++ (set PEANO_INSTALL_DIR to the llvm-aie dir)")
    mlir_aie = os.environ.get("MLIR_AIE") or str(
        Path(XDNA_HOME) / "iron" / "mlir-aie" / "v132")
    emitter = Path(mlir_aie) / "programming_examples" / "basic" / \
        "matrix_multiplication" / "whole_array" / "whole_array.py"
    if not emitter.exists():
        missing.append(
            f"mlir-aie checkout with whole_array (set MLIR_AIE; tried {mlir_aie})")
    mlir_aie_dir = os.environ.get("MLIR_AIE_DIR")
    if not mlir_aie_dir or not (Path(mlir_aie_dir) / "include" / "aie_api" / "aie.hpp").exists():
        missing.append(
            "the mlir_aie wheel include dir (set MLIR_AIE_DIR to .../site-packages/mlir_aie)")
    if importlib.util.find_spec("aie") is None:
        missing.append(
            "the mlir-aie Python package ('aie'; run the compiler in the IRON env)")
    if missing:
        raise StackNotReadyError(
            "IRON/AIE compile toolchain incomplete: " + "; ".join(missing))
    return IronToolchain(aiecc=aiecc, clang=str(clang), mlir_aie=mlir_aie,
                         mlir_aie_dir=mlir_aie_dir)


def _capture(argv: list[str], *, cwd: str | Path, step: str,
             timeout: int = COMPILE_TIMEOUT) -> str:
    """Run one compile step; a timeout or failure is a `StackNotReadyError`.

    One launch site for all three steps (the S603 review is here, not at three
    call sites): `argv[0]` is `sys.executable` or a `IronToolchain` path --
    `find_toolchain` resolves `aiecc` once with `shutil.which` and checks the
    clang executable bit, so every element is absolute or a literal/int flag.
    """
    try:
        proc = subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True,  # noqa: S603 -- argv[0]=sys.executable or IronToolchain.{clang,aiecc} (absolute, resolved once in find_toolchain); other elements are literal flags and ints
                              timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise StackNotReadyError(
            f"{step} did not answer within {timeout}s (compile toolchain wedged?)") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        raise StackNotReadyError(
            f"{step} failed (exit {proc.returncode}): {' | '.join(tail)}")
    return proc.stdout


def build_kernels(geometry: BertGeometry, out_dir: str | Path,
                  toolchain: IronToolchain,
                  timeout: int = COMPILE_TIMEOUT,
                  target: str = HOST_KERNEL_TARGET) -> list[dict]:
    """Emit + compile the four bf16 GEMM kernels for `geometry` into `out_dir`.

    The exact recipe `iron/designs/build_attention_gemms.sh` encodes: emit MLIR
    with whole_array (`--dev npu --dtype_in bf16 --dtype_out bf16`), compile
    `mm.cc` with the tile dims read back from the emitted design's own
    `link_with` name (never the caller's variables -- aiecc reuses a stale
    `mm_<m>x<k>x<n>.o` otherwise), then link both artifacts with aiecc.
    """
    if target not in KERNEL_TARGETS:
        raise ValueError(f"unknown kernel target {target!r} (expected one of {KERNEL_TARGETS})")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(toolchain.mlir_aie) / "programming_examples" / "basic" / \
        "matrix_multiplication" / "whole_array"
    emitter = str(src / "whole_array.py")
    mm_cc = str(Path(toolchain.mlir_aie) / "aie_kernels" / target / "mm.cc")
    records = []
    for shape in geometry.shapes:
        mlir = out / f"{shape.name}.mlir"
        mlir.write_text(_capture(
            [sys.executable, emitter, "--dev", "npu", "--dtype_in", "bf16",
             "--dtype_out", "bf16", "--trace_size", "0",
             "-M", str(NPU_COMPILED_M), "-K", str(shape.K), "-N", str(shape.N),
             "-m", str(TILE_M), "-k", str(TILE_K), "-n", str(TILE_N),
             "--n-aie-cols", str(N_AIE_COLS)],
            cwd=src, step=f"whole_array.py emit for {shape.name}", timeout=timeout), encoding="utf-8")
        match = re.search(r"mm_\d+x\d+x\d+", mlir.read_text(encoding="utf-8"))
        if match is None:
            raise StackNotReadyError(
                f"the emitted MLIR for {shape.name} has no mm_<m>x<k>x<n> kernel name")
        tile = match.group(0)
        dm, dk, dn = (int(v) for v in tile.split("_", 1)[1].split("x"))
        _capture(
            [toolchain.clang, "-O2", "-std=c++20",
             f"--target={target}-none-unknown-elf",
             "-DNDEBUG", "-Dbf16_bf16_ONLY",
             f"-DDIM_M={dm}", f"-DDIM_K={dk}", f"-DDIM_N={dn}",
             f"-I{Path(toolchain.mlir_aie_dir) / 'include'}",
             f"-I{Path(toolchain.mlir_aie) / 'include'}",
             "-c", mm_cc, "-o", str(out / f"{tile}.o")],
            cwd=out, step=f"Peano compile of mm.cc for {shape.name}", timeout=timeout)
        _capture(
            [toolchain.aiecc, "--aie-generate-xclbin", "--aie-generate-npu-insts",
             "--no-compile-host", "--no-xchesscc", "--no-xbridge",
             f"--xclbin-name={shape.name}.xclbin",
             f"--npu-insts-name={shape.name}.insts.bin", f"{shape.name}.mlir"],
            cwd=out, step=f"aiecc link for {shape.name}", timeout=timeout)
        xclbin = out / f"{shape.name}.xclbin"
        insts = out / f"{shape.name}.insts.bin"
        if not xclbin.exists() or not insts.exists():
            raise StackNotReadyError(
                f"aiecc reported success but did not write {xclbin.name}/{insts.name}")
        records.append({
            "name": shape.name, "K": shape.K, "N": shape.N,
            "xclbin": xclbin.name, "insts": insts.name,
            "xclbin_bytes": xclbin.stat().st_size,
            "insts_bytes": insts.stat().st_size,
            "xclbin_sha256": hashlib.sha256(xclbin.read_bytes()).hexdigest(),
        })
    return records


# ─── manifest: the one record between compile and runtime ───────────────────

def family_dir(family: str) -> Path:
    return Path(gemms_root()) / family


def manifest_path_for(family: str) -> Path:
    return family_dir(family) / MANIFEST_NAME


def write_manifest(manifest: Mapping, path: str | Path) -> None:
    """Write a family manifest (the pure on-disk fields only)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "schema": MANIFEST_SCHEMA,
        "family": manifest["family"],
        "target": manifest.get("target", HOST_KERNEL_TARGET),
        "M": manifest["M"],
        "batch": manifest["batch"],
        "max_seq": manifest["max_seq"],
        "hidden": manifest["hidden"],
        "intermediate": manifest["intermediate"],
        "shapes": [{k: s[k] for k in _MANIFEST_SHAPE_KEYS} for s in manifest["shapes"]],
        "models": sorted((dict(m) for m in manifest["models"]),
                         key=lambda m: m["alias"]),
    }
    out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_manifest(path: str | Path) -> dict:
    """Read and validate a family manifest; adds `dir` (the manifest's parent).

    The geometry is validated against the engine's compiled constants here, so
    a manifest compiled at a different M/seq is refused by data, not by a device
    assert far from the cause.
    """
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("schema") != MANIFEST_SCHEMA:
        raise RuntimeError(
            f"manifest {p}: unsupported schema {data.get('schema')!r} "
            f"(this engine reads schema {MANIFEST_SCHEMA})")
    for key in ("family", "M", "batch", "max_seq", "hidden", "intermediate",
                "shapes", "models"):
        if key not in data:
            raise RuntimeError(f"manifest {p}: missing '{key}'")
    target = data.get("target", HOST_KERNEL_TARGET)
    if target not in KERNEL_TARGETS:
        raise RuntimeError(
            f"manifest {p}: unknown kernel target {target!r} "
            f"(expected one of {KERNEL_TARGETS})")
    data["target"] = target
    if data["M"] != NPU_COMPILED_M:
        raise RuntimeError(
            f"manifest {p} was compiled at M={data['M']}, but this engine's "
            f"compiled geometry is M={NPU_COMPILED_M} (engine/npu_geometry.py)")
    # (#227) the kernels are strict in M only; (batch, seq) is a host-side
    # split, so any seq that divides M is admissible, and batch must be
    # exactly M // seq (the embed driver pads batch*seq rows to M)
    if data["max_seq"] < 1 or data["M"] % data["max_seq"]:
        raise RuntimeError(
            f"manifest {p}: max_seq={data['max_seq']} does not divide "
            f"M={data['M']}")
    if data["batch"] != data["M"] // data["max_seq"]:
        raise RuntimeError(
            f"manifest {p}: batch={data['batch']} != M // max_seq "
            f"({data['M'] // data['max_seq']})")
    for s in data["shapes"]:
        missing = [k for k in ("name", "K", "N", "xclbin", "insts") if k not in s]
        if missing:
            raise RuntimeError(
                f"manifest {p}: shape entry missing {', '.join(missing)}")
    for m in data["models"]:
        missing = [k for k in ("alias", "hf_id", "pooling", "n_heads", "n_layers")
                   if k not in m]
        if missing:
            raise RuntimeError(
                f"manifest {p}: model entry missing {', '.join(missing)}")
    data["dir"] = str(p.parent)
    return data


def read_family_manifest(family: str) -> dict | None:
    """The manifest for a compiled family, or None if no family dir has one."""
    path = manifest_path_for(family)
    if not path.exists():
        return None
    return read_manifest(path)


def compiled_specs() -> dict[str, ModelSpec]:
    """Every model registered by a compiled family manifest in the gemms root.

    Scanned by `models.resolve` and `xdna-embed list`, so a compiled model is
    NPU-ready in the next process with no edit to the static REGISTRY.
    """
    root = Path(gemms_root())
    out: dict[str, ModelSpec] = {}
    if not root.is_dir():
        return out
    for mp in sorted(root.glob(f"*/{MANIFEST_NAME}")):
        data = read_manifest(mp)
        for entry in data["models"]:
            out[entry["alias"]] = ModelSpec(
                alias=entry["alias"], hf_id=entry["hf_id"],
                dim=int(data["hidden"]),
                max_seq=int(entry.get("max_seq", data["max_seq"])),
                pooling=entry["pooling"], normalize=True, npu=data["family"])
    return out


def _kernels_present(manifest: Mapping) -> bool:
    d = Path(manifest["dir"])
    return all((d / s["xclbin"]).exists() and (d / s["insts"]).exists()
               for s in manifest["shapes"])


def compile_model(model: str, *, alias: str | None = None,
                  pooling: str | None = None,
                  config: Mapping | None = None,
                  max_seq: int | None = None,
                  toolchain: IronToolchain | None = None,
                  target: str = HOST_KERNEL_TARGET) -> CompileResult:
    """Compile `model` (HF id, local dir, or registry alias) for the NPU.

    Builds the four bf16 GEMM kernels for the model's shape family into
    `$XDNA_GEMM_ROOT/<family>` (default `$XDNA_HOME/iron/gemms/<family>`), reusing
    an existing family's kernels when they are all on disk, and records the
    model in `manifest.json` under `alias` (default: the model id as given).

    (#227) `max_seq` records the host-side (batch, seq) split this model pads
    to (default NPU_MAX_SEQ); it is per-entry manifest state, the kernels are
    strict in M only.
    """
    hf_id = REGISTRY[model].hf_id if model in REGISTRY else model
    alias = alias or model
    if alias in REGISTRY:
        raise ValueError(
            f"alias '{alias}' is already a registered model (npu adapter "
            f"'{REGISTRY[alias].npu}'); pass --alias to register the compiled "
            f"family under another name")
    if config is None:
        config = read_config(hf_id)
    geom = geometry_from_config(config, pooling=pooling, max_seq=max_seq)
    geglu = config.get("feed_forward_type") == "geglu"
    activation = "geglu" if geglu else config.get("activation", "gelu")
    if activation not in ACTIVATIONS:
        raise ValueError(
            f"unknown activation '{activation}' (choose from "
            f"{', '.join(ACTIVATIONS)})")
    norm_order = config.get("norm_order", "post")
    if norm_order not in ("pre", "post"):
        raise ValueError(
            f"unknown norm_order '{norm_order}' (choose from 'pre', 'post')")
    mp = manifest_path_for(geom.family)
    existing = read_manifest(mp) if mp.exists() else None
    if (existing is not None and _kernels_present(existing)
            and existing.get("target") == target):
        shapes = [dict(s) for s in existing["shapes"]]
        models = [dict(m) for m in existing["models"]]
        reused = True
    else:
        tc = toolchain or find_toolchain()
        shapes = build_kernels(geom, manifest_path_for(geom.family).parent, tc,
                               target=target)
        models = []
        reused = False
    causal = bool(config.get("causal_attention", False))
    alibi = config.get("position_embedding_type") == "alibi"
    entry = geom.model_entry(alias, hf_id, causal=causal,
                             activation=activation, norm_order=norm_order,
                             alibi=alibi, max_seq=geom.max_seq)
    if config.get("image_size"):
        # CLIP vision tower (#233): the entry carries the unfold geometry
        entry["vision"] = True
        entry["image_size"] = int(config["image_size"])
        entry["patch_size"] = int(config["patch_size"])
    # entries compiled before per-entry seq existed (#227) carry no max_seq;
    # backfill them with the family default the manifest declares
    for m in models:
        m.setdefault("max_seq", existing["max_seq"] if existing
                     else geom.max_seq)
    models = [m for m in models if m["alias"] != alias] + [entry]
    manifest = {
        "family": geom.family, "target": target, "M": NPU_COMPILED_M,
        "batch": NPU_COMPILED_M // geom.max_seq, "max_seq": geom.max_seq,
        "hidden": geom.hidden,
        "intermediate": geom.intermediate, "shapes": shapes, "models": models,
    }
    write_manifest(manifest, mp)
    return CompileResult(alias=alias, family=geom.family, manifest_path=str(mp),
                         shapes=tuple(shapes), reused=reused)
