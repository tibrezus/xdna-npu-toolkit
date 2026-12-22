"""Embedding inference runner for the AMD XDNA 1 (Phoenix) NPU via VitisAI EP.

This module is the "actual end-to-end embedding inference" runner. It is
written against the **real** AMD VitisAI runtime API (reverse-engineered from
`onnxruntime-vitisai` 1.23.3 / `ryzenai-onnx-utils` 0.12 / `ryzenai-dynamic-
dispatch` 1.7.1 installed live on a Ryzen 7 7840HS).

Two-mode design (because of the model-compilation gate, see embed.py):

  * NPU mode  -- runs a *pre-compiled* Phoenix embedding model on the NPU.
    Requires either (a) a published PHX-compiled embedding model, or
    (b) AMD's account-gated installer to compile one. The runner is ready for
    either the moment it lands.
  * CPU mode  -- a dependency-light reference path that runs the *same* ONNX
    embedding model on CPU via stock onnxruntime. Useful to (i) prove the
    model + tokenizer + pooling pipeline is correct, (ii) generate the
    reference vectors the NPU result must match, and (iii) be a working RAG
    embedding backend today, while the compiler-gate is unresolved.

Architecture
------------
The runtime pattern (from ryzenai_onnx_utils/vaiml.py + auto.py) is:

    so = ort.SessionOptions()
    so.add_session_config_entry("dd_root", <ryzenai_dynamic_dispatch pkg>)  # 4x4/PHX kernels
    if compiled_cache: so.add_session_config_entry("dd_cache", <cache dir>)
    so.register_custom_ops_library(<voe/lib/libcustom_op_library.so>)
    s = ort.InferenceSession(model, so,
            providers=["VitisAIExecutionProvider"],
            provider_options=[{"config_file": <vaip.json>, "cache_dir": <cache>}])

where the vaip.json pins device to "phx" for this hardware:

    {"passes":[{"name":"init","plugin":"vaip-pass_init"},
               {"name":"device","plugin":"vaip-pass_device","device":"phx"}],
     "target":"VAIML","targets":[{"name":"VAIML","pass":["init","device"]}]}
"""

from __future__ import annotations

import json
import math
import os
import glob
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Reuse the env/loc helpers from embed.py (kept cohesive), plus the marker
# protocol constants and matcher (#95: one home for the subprocess marker
# vocabulary).
from .embed import (
    MARKER_ELAPSED_MS,
    MARKER_EMBEDDING,
    MARKER_ERROR,
    MARKER_IDS,
    MARKER_INPUTS,
    MARKER_OUTPUTS,
    MARKER_TOKERR,
    marker_payload,
)
from .stack import (
    custom_op_lib,
    ep_env,
    find_python312,
    stack_facts,
)
from .errors import StackNotReadyError
from .timeouts import MODEL_RUN_TIMEOUT

# The interpreter capability probe `python -c "import transformers, onnxruntime"`.
# Not in timeouts.py: one consumer only. A heavyweight import is legitimately
# seconds-slow (warm `import torch` measured 0.8 s here, cold with transformers
# several seconds more), an order of magnitude above the ~1-3 s inventory probes,
# so PROBE_TIMEOUT's headroom rationale does not transfer. 10 s bounds a broken
# or hung interpreter without failing a cold healthy one (pinned by
# test_runner_enable.py).
IMPORT_PROBE_TIMEOUT = 10

VAIP_CONFIG_DEVICE_PHX = {
    "passes": [
        {"name": "init", "plugin": "vaip-pass_init"},
        {"name": "device", "plugin": "vaip-pass_device", "device": "phx"},
    ],
    "target": "VAIML",
    "targets": [{"name": "VAIML", "pass": ["init", "device"]}],
}


# One home for the compiled-model location (#103): the default directory, the
# env override's name and the resolution order all live here. cli.py derives
# its --models-dir/--model help text and the missing-model hint from these, so
# the path is a literal in exactly this module (tests/test_single_source.py
# pins that; it drifted to three inline copies before).
MODELS_DIR_ENV = "XDNA_MODELS_DIR"


def default_models_dir() -> Path:
    """The compiled-model directory used when nothing overrides it."""
    return Path.home() / ".local" / "share" / "ryzen-ai-models"


@dataclass
class EmbedConfig:
    """Where to find a compiled PHX embedding model + cache.

    By default we look under the standard ryzen-ai model layout
    (``<dir>/<model>/`` containing the compiled ONNX + ``cache/``). Override
    the directory with an explicit value (--models-dir) or the env var named
    by MODELS_DIR_ENV (its value is `~`-expanded, as engine's XDNA_HOME is);
    resolution happens at construction, not import, so an override set after
    import still counts.
    """

    models_dir: Path | None = None    # None/blank = resolved in __post_init__
    model_name: str = ""              # e.g. "bert-mini-embedding-phx"
    device: str = "phx"               # phx (XDNA1) | stx (XDNA2)
    cache_subdir: str = "cache"       # compiled subgraph cache
    compiled_onnx: str = "model_compiled.onnx"

    def __post_init__(self):
        # Explicit value > env var > default, resolved HERE, not as a class-level
        # default: a dataclass default evaluates once at import, freezing
        # Path.home() and the env, so no test could prove the override works.
        #
        # Blank is NOT a value: `--models-dir ""` or XDNA_MODELS_DIR="  " must
        # fall through to the next source rather than become Path(""), which
        # silently means CWD -- a model lookup that would then fail with
        # "model not found" pointing at a directory nobody chose. An explicit
        # path gets the same expanduser() as the env var, so `--models-dir
        # ~/m` and `XDNA_MODELS_DIR=~/m` name the same directory (asymmetric
        # tilting was the #118 review finding: the flag silently created a
        # literal `~` directory instead).
        explicit = self.models_dir
        if isinstance(explicit, Path):
            # A Path is not a str, so a blank PATH object would skip the str
            # check and survive as Path("   "): strip it the same way.
            explicit = None if not str(explicit).strip() else explicit
        elif isinstance(explicit, str) and not explicit.strip():
            explicit = None
        if explicit is None:
            env = (os.environ.get(MODELS_DIR_ENV) or "").strip()
            self.models_dir = (Path(env).expanduser() if env
                               else default_models_dir())
        else:
            # strip() BEFORE expanduser: `--models-dir " ~/x "` must name the
            # same directory as the env var spelling of the same text.
            self.models_dir = Path(str(explicit).strip()).expanduser()

    @property
    def model_dir(self) -> Path:
        return self.models_dir / self.model_name

    @property
    def cache_dir(self) -> Path:
        return self.model_dir / self.cache_subdir


@dataclass
class EmbedResult:
    text: str
    device: str                       # "NPU" | "CPU"
    embedding: list[float] | None = None
    dim: int = 0
    ms: float = 0.0
    error: str = ""
    # Model-I/O diagnostics as reported by the scripts' ids/inputs/outputs
    # markers: the tokenizer's feed keys and the live session's input/output
    # names -- what a failed compiled-PHX run needs to be diagnosable.
    io: dict[str, list[str]] = field(default_factory=dict)


def _vaip_config(path: Path, device: str) -> str:
    cfg = json.loads(json.dumps(VAIP_CONFIG_DEVICE_PHX))
    cfg["passes"][1]["device"] = device
    path.write_text(json.dumps(cfg, indent=2))
    return str(path)


def _py_in_this_or_py312() -> str:
    """The interpreter that has the AMD stack. We assume embed-setup ran."""
    py = find_python312()
    if not py:
        raise StackNotReadyError(
            "No CPython 3.12 with the AMD VitisAI stack found. "
            "Run `xdna-npu embed-setup` first (needs Python 3.12)."
        )
    return py


def cpu_python_with_transformers() -> str:
    """Find an interpreter that can run transformers (for the CPU reference path).

    Checks, in order: any explicit override (caller), common venv locations,
    the system interpreter. Returns the first one where `import transformers`
    succeeds, else the system interpreter (the caller will then get a clear
    ModuleNotFoundError).
    """
    candidates: list[str] = []
    # 1. uv-managed CPython 3.12 base interpreters
    py312 = find_python312()
    if py312:
        candidates.append(py312)
    # 2. likely venvs that embed-setup or the user created (have transformers)
    candidates += sorted(glob.glob(os.path.expanduser(  # noqa: PTH111,PTH207  -- expanduser (PTH111: Path(...).expanduser() raises RuntimeError in arbitrary-uid containers, pinned in tests/test_runner_enable.py) inside the monkeypatched candidate seam (PTH207: tests patch runner.glob.glob; Path.glob widens a wildcard-led component like venvs/* to dotfiles -- measured)
        "~/.local/share/uv/venvs/*/bin/python*")))
    candidates += sorted(glob.glob("/tmp/*/env312/bin/python"))  # noqa: PTH207  -- the monkeypatched candidate seam (tests patch runner.glob.glob); Path.glob widens `*` to dotfiles
    candidates += sorted(glob.glob(os.path.expanduser("~/.venv*/bin/python*")))  # noqa: PTH111,PTH207  -- expanduser (PTH111: Path(...).expanduser() raises RuntimeError in arbitrary-uid containers, pinned in tests/test_runner_enable.py) inside the monkeypatched candidate seam (PTH207: tests patch runner.glob.glob; the dot-led .venv* shows no glob/pathlib dotfile widening -- measured)
    candidates.append(sys.executable)
    seen = set()
    for py in candidates:
        if py in seen or not shutil.which(py) and not Path(py).exists():
            continue
        seen.add(py)
        try:
            r = subprocess.run([py, "-c", "import transformers, onnxruntime"],  # noqa: S603 -- argv[0]=py candidate from the pinned candidate globs (absolute interpreter paths), fixed `-c` import probe
                               capture_output=True, timeout=IMPORT_PROBE_TIMEOUT)
            if r.returncode == 0:
                return py
        except (OSError, subprocess.SubprocessError):
            # Probe of one interpreter candidate: missing binary (OSError) or
            # a hung import (SubprocessError) means "candidate unusable" --
            # the correct-by-design skip #93 pinned. Anything else is a bug.
            continue
    return sys.executable


# --- the NPU path (requires a compiled PHX model) ------------------------------

def _npu_session_script(compiled: str, vaip: str, cache: str, site: str) -> str:
    """The NPU-session half of the generated script, extracted so the marker
    linkage is testable without a device (#95). Marker strings come from
    embed.py's protocol home -- never restate them here."""
    return f"""
import os, time, numpy as np, onnxruntime as ort
so = ort.SessionOptions()
so.add_session_config_entry("dd_root", os.environ["DD_ROOT"])
so.add_session_config_entry("dd_cache", {cache!r})
try:
    so.register_custom_ops_library({custom_op_lib(site)!r})
except Exception as e:
    print({MARKER_ERROR!r} + " custom_op: " + str(e)[:300]); raise SystemExit(2)
s = ort.InferenceSession({compiled!r}, so,
    providers=["VitisAIExecutionProvider"],
    provider_options=[{{"config_file": {vaip!r}, "cache_dir": {cache!r}, "enable_preemption":"0"}}])
# A compiled embedding model's I/O names are model-specific; expose them.
print({MARKER_INPUTS!r}, ",".join(i.name for i in s.get_inputs()))
print({MARKER_OUTPUTS!r}, ",".join(o.name for o in s.get_outputs()))
"""


def run_on_npu(text: str, cfg: EmbedConfig, python: str | None = None) -> EmbedResult:
    """Run a *pre-compiled* PHX embedding model on the NPU.

    Prerequisites (one of):
      - a published PHX-compiled embedding model placed under cfg.model_dir, OR
      - a model you compiled yourself with AMD's account-gated installer.

    Returns an EmbedResult with device="NPU", or an error describing which
    prerequisite is missing.
    """
    python = python or _py_in_this_or_py312()
    facts = stack_facts(python)          # ONE site probe (#169)
    site = facts.site or ""
    compiled = cfg.model_dir / cfg.compiled_onnx
    if not compiled.exists():
        return EmbedResult(
            text=text, device="NPU",
            error=f"compiled PHX model not found at {compiled}. No public "
                  "PHX-compiled embedding model exists yet (the lone HF one is "
                  "Strix/XDNA2-only). Either publish one or compile with AMD's "
                  "account-gated installer (see wiki: Compile-Embeddings).",
        )

    env = ep_env(site)                   # takes the SITE the facts already probed
    vaip = _vaip_config(cfg.model_dir / "vitisai_config.json", cfg.device)
    cache = str(cfg.cache_dir)
    script = _npu_session_script(str(compiled), vaip, cache, site)
    # NOTE: real input ids must be produced by the matching tokenizer. We pass
    # the text through; the model dir is expected to bundle the tokenizer too.
    tokenizer_script = _tokenizer_run_script(cfg)
    full = tokenizer_script + "\n" + script + "\n" + _embed_call_script()
    proc = subprocess.run([python, "-c", full, text], capture_output=True,  # noqa: S603 -- argv[0]=validated python; `-c` literal + the text to embed as a separate argv element (data, never a path/binary)
                          text=True, env=env, timeout=MODEL_RUN_TIMEOUT)
    return _parse_embed_run(proc, text, device="NPU")


# --- the CPU reference path (works today, no compiler gate) --------------------

def run_on_cpu(text: str, model_onnx: str, *, tokenizer_dir: str | None = None,
               python: str | None = None) -> EmbedResult:
    """Run a stock ONNX embedding model on CPU as the reference backend.

    Uses stock onnxruntime (no VitisAI) so it works without any NPU/compiler.
    Produces the ground-truth vector the NPU run must match.

    ``python`` defaults to a venv that has transformers; pass ``--python`` if
    your system interpreter lacks it.
    """
    python = python or cpu_python_with_transformers()
    # `model_onnx` is a path; an EMPTY value means "no model given", NOT the
    # cwd. Path("") == Path(".") and Path(".").exists() is True, so a bare
    # `Path(model_onnx).exists()` guard treats "" as a PRESENT model and the
    # call SPAWNS the CPU script (which then fails with the confusing
    # "no __EMB__ marker" protocol-mismatch text, not "model not found"). The
    # CLI guards this at cli.py's `--cpu` branch (cli.py#if not args.model);
    # run_on_cpu is a library API callable DIRECTLY, so the guard belongs here
    # too -- the CLI guard is not the single home for an API-level input. Same
    # empty-means-absent contract the NPU path settled on in #118.
    if not model_onnx or not Path(model_onnx).exists():
        return EmbedResult(text=text, device="CPU",
                           error=f"ONNX model not found: {model_onnx}")
    script = _cpu_embed_script(model_onnx, tokenizer_dir)
    proc = subprocess.run([python, "-c", script, text], capture_output=True,  # noqa: S603 -- same shape as :285 -- text passed as argv data
                          text=True, timeout=MODEL_RUN_TIMEOUT)
    return _parse_embed_run(proc, text, device="CPU")


# --- script builders (kept tiny & explicit) ------------------------------------

def _tokenizer_run_script(cfg: EmbedConfig) -> str:
    tok_dir = cfg.model_dir / "tokenizer"
    return (
        "import sys, json\n"
        f"tok_dir = {str(tok_dir)!r}\n"
        "text = sys.argv[1] if len(sys.argv)>1 else ''\n"
        "try:\n"
        "    from transformers import AutoTokenizer\n"
        "    tok = AutoTokenizer.from_pretrained(tok_dir)\n"
        "    enc = tok(text, padding='max_length', truncation=True, max_length=128, return_tensors='np')\n"
        "    import numpy as np\n"
        f"    print({MARKER_IDS!r}, json.dumps({{k: v.tolist() for k,v in enc.items()}}))\n"
        "except Exception as e:\n"
        f"    print({MARKER_TOKERR!r} + ' ' + str(e)[:300])\n"
    )


def _embed_call_script() -> str:
    return (
        "import numpy as np, time, json\n"
        "ids = None\n"
        "# the tokenizer/session scripts' ids/inputs/outputs markers are parsed\n"
        "# by the parent into EmbedResult.io (model-I/O diagnostics)\n"
    )


def _cpu_embed_script(model_onnx: str, tokenizer_dir: str | None) -> str:
    td = tokenizer_dir or os.path.dirname(os.path.abspath(model_onnx))  # noqa: PTH100,PTH120  -- dirname(abspath(x)): abspath normalises lexically (consumes `..`) and never resolves symlinks; absolute() keeps `..`, resolve() also resolves them, and no pathlib form yields this string (all three pinned apart in tests/test_marker_protocol.py)
    return _CPU_EMBED_TEMPLATE.format(td=td, model_onnx=model_onnx,
                                      emb_marker=MARKER_EMBEDDING,
                                      ms_marker=MARKER_ELAPSED_MS)


_CPU_EMBED_TEMPLATE = '''
import sys, time, json, numpy as np
from transformers import AutoTokenizer
import onnxruntime as ort

text = sys.argv[1]
tok = AutoTokenizer.from_pretrained({td!r})
enc = tok([text], padding='max_length', truncation=True, max_length=128, return_tensors='np')
s = ort.InferenceSession({model_onnx!r}, providers=['CPUExecutionProvider'])
feeds = {{k: v for k, v in enc.items() if k in {{i.name for i in s.get_inputs()}}}}
t0 = time.perf_counter()
out = s.run(None, feeds)
dt = (time.perf_counter() - t0) * 1000

out_by = dict(zip([o.name for o in s.get_outputs()], out))
mask = feeds.get('attention_mask')
# Masked mean-pool over token states (the standard sentence-transformers recipe).
# We deliberately ignore a raw BERT 'pooler' output: on a base (non-sentence-
# tuned) model it is dominated by the [CLS] train-head and produces near-identical
# vectors for any input, which is useless for similarity/RAG.
h = out_by['last_hidden_state'][0].astype(float)  # (seq, dim)
m = mask[0].astype(float).reshape(-1, 1)            # (seq, 1)
emb = (h * m).sum(0) / (m.sum() + 1e-9)
emb = (emb / (np.linalg.norm(emb) + 1e-12)).tolist()
print('{emb_marker}', json.dumps(emb))
print('{ms_marker}', round(dt, 2))
'''


def _parse_embed_run(proc: subprocess.CompletedProcess, text: str, *, device: str) -> EmbedResult:
    """Turn a generated script's marker output into an EmbedResult.

    Desync/corruption contract -- every failure is loud, never a silently
    wrong result (review of #110; this TIGHTENS the pre-review behaviour,
    which left a seen-but-malformed marker quiet):
      * the script declares a failure (__ERR__/__TOKERR__) -> that message;
      * a marker is present but its payload is unusable (empty, not JSON, not
        a non-empty list of numbers, not a float) -> a diagnosed error. A
        prefix-collided log line (__EMB__DEBUG ...) is not a marker at all
        (marker_payload enforces the delimiter) and cannot disarm the checks
        below;
      * clean exit with the embedding marker never seen -> writer/reader
        protocol mismatch error.
    """
    out = proc.stdout + proc.stderr
    emb: list | None = None
    ms = 0.0
    io: dict[str, list[str]] = {}
    err = ""            # script-declared (__ERR__/__TOKERR__); last one wins
    # Per-channel diagnoses, one slot per marker: with a SINGLE slot, a later
    # VALID marker cleared an earlier CORRUPT one (`__IDS__ not-json` followed
    # by a valid `__INPUTS__ x`, which reported error=""), the silent path #95
    # to close. Within one channel last occurrence wins (a retry re-emits).
    emb_problem = ms_problem = ids_problem = inputs_problem = outputs_problem = ""
    for line in out.splitlines():
        payload = marker_payload(line, MARKER_EMBEDDING)
        if payload is not None:
            try:
                parsed = json.loads(payload)
            except ValueError as exc:
                emb, emb_problem = None, (f"unusable {MARKER_EMBEDDING} payload "
                                          f"(not JSON: {exc.__class__.__name__}): "
                                          f"{payload[:200]!r}")
                continue
            if not isinstance(parsed, list) or not parsed:
                emb, emb_problem = None, (f"unusable {MARKER_EMBEDDING} payload "
                                          f"(expected a non-empty list, got "
                                          f"{type(parsed).__name__}): {payload[:200]!r}")
                continue
            # NaN/inf satisfy isinstance(v, float) and json.loads accepts them
            # (Python extension, not JSON grammar) -- an embedding of NaN is
            # indistinguishable downstream from a valid one, so it is a payload
            # problem, not a value.
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                       and math.isfinite(v) for v in parsed):
                emb, emb_problem = None, (f"unusable {MARKER_EMBEDDING} payload "
                                          f"(elements must be finite numbers): "
                                          f"{payload[:200]!r}")
                continue
            emb, emb_problem = parsed, ""
            continue
        payload = marker_payload(line, MARKER_ELAPSED_MS)
        if payload is not None:
            try:
                ms = float(payload)
                if not math.isfinite(ms):
                    raise ValueError(f"not finite: {payload!r}")
                ms_problem = ""
            except ValueError:
                ms_problem = (f"unusable {MARKER_ELAPSED_MS} payload "
                              f"(not a float): {payload[:200]!r}")
            continue
        payload = marker_payload(line, MARKER_IDS)
        if payload is not None:
            # The writer emits a JSON OBJECT ({key: token_ids}); the reader
            # wants its KEYS. Accepting any iterable was a real crash: `__IDS__
            # [1, 2]` produced io['tokenizer_keys'] == [1, 2] and cli.py's
            # ', '.join(names) raised TypeError inside the error path.
            try:
                parsed = json.loads(payload)
                if not isinstance(parsed, dict):
                    raise TypeError(f"got {type(parsed).__name__}, expected an object")
                io["tokenizer_keys"] = [str(k) for k in parsed]
                ids_problem = ""
            except (ValueError, TypeError) as exc:
                ids_problem = (f"unusable {MARKER_IDS} payload (not a JSON "
                               f"object: {exc.__class__.__name__}): {payload[:200]!r}")
            continue
        payload = marker_payload(line, MARKER_INPUTS)
        if payload is not None:
            names = [x.strip() for x in payload.split(",") if x.strip()]
            if names:
                io["model_inputs"], inputs_problem = names, ""
            else:
                inputs_problem = f"{MARKER_INPUTS} marker carried no names"
            continue
        payload = marker_payload(line, MARKER_OUTPUTS)
        if payload is not None:
            names = [x.strip() for x in payload.split(",") if x.strip()]
            if names:
                io["model_outputs"], outputs_problem = names, ""
            else:
                outputs_problem = f"{MARKER_OUTPUTS} marker carried no names"
            continue
        payload = marker_payload(line, MARKER_TOKERR)
        if payload is not None:
            err = ("tokenizer error: " + payload) if payload \
                else f"{MARKER_TOKERR} marker carried no message"
            continue
        payload = marker_payload(line, MARKER_ERROR)
        if payload is not None:
            err = payload or f"{MARKER_ERROR} marker carried no message"

    if not err:
        err = "; ".join(p for p in (emb_problem, ms_problem, ids_problem,
                                   inputs_problem, outputs_problem) if p)
    if proc.returncode not in (0, None) and not err:
        err = f"process exit {proc.returncode}: {out.strip()[-400:]}"
    if emb is None and not err:
        # Loud, not silent (#95): a clean exit with no marker at all means the
        # writer and reader halves of the marker protocol have drifted (or the
        # script died before printing). Returning an empty embedding with
        # error="" would masquerade as a successful run.
        err = (f"no {MARKER_EMBEDDING} marker in output (exit {proc.returncode}); "
               f"the script produced no embedding and reported no error -- "
               f"possible writer/reader protocol mismatch. output tail: "
               f"{out.strip()[-400:]}")
    dim = len(emb) if emb else 0
    return EmbedResult(text=text, device=device, embedding=emb, dim=dim, ms=ms,
                       error=err, io=io)


# --- CLI-facing entry ----------------------------------------------------------

def status() -> dict:
    """Report NPU-run readiness without actually running (for `embed status`).

    Reads ONE fact set (`stack.stack_facts`); the gate is `installed`
    (dynamic-dispatch kernels + custom-op library), which is deliberately not
    `probe_ep`'s `ep_probeable` (`voe` only) -- see CONTEXT.md #169."""
    facts = stack_facts()
    return {
        "python3.12": facts.python,
        "vitisai_stack_installed": facts.installed,
        "custom_op_lib": facts.custom_op_lib,
        "note": ("Ready to RUN a pre-compiled PHX embedding model. "
                 "Compiling your own still needs AMD's installer.")
                if facts.has_dynamic_dispatch
                else "Run `xdna-npu embed-setup` first.",
    }


if __name__ == "__main__":  # quick manual smoke
    st = status()
    print(json.dumps(st, indent=2))
