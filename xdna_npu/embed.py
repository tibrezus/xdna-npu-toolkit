"""AMD VitisAI Execution Provider setup + probe for the XDNA 1 NPU.

This module captures the working recipe for driving the XDNA (Phoenix/Hawk
Point) NPU via AMD's public ``onnxruntime-vitisai`` stack on Linux. It exists
because the stock distribution makes this painful:

  * the AMD wheels are ``cp312`` (system Python is often newer, e.g. 3.14);
  * the VitisAI EP loads a pile of shared objects from ``voe/lib`` that must be
    on ``LD_LIBRARY_PATH`` or it fails with "cannot open shared object file";
  * the EP needs ``dd_root`` (the ``ryzenai_dynamic_dispatch`` package dir) as a
    session-config entry to use the dynamic-dispatch (4x4 / Phoenix) kernels.

What this proves
----------------
``probe_ep()`` instantiates ``VitisAIExecutionProvider`` against the live
Phoenix NPU. On a Ryzen 7 7840HS this returns::

    providers: ['VitisAIExecutionProvider', 'CPUExecutionProvider']

i.e. the NPU execution provider *initializes on XDNA 1*. That is the headline
result: unlike LLMs (whose runtimes reject Phoenix), **embedding/CNN/transformer
inference is runtime-supported on XDNA 1 on Linux.**

The one remaining gate is *model compilation*: the publicly-installable Linux
wheels are "deployment-only" (they run pre-compiled models but emit
``Model compilation is not supported in a deployment only installation`` if you
ask them to compile an ONNX graph at runtime). The full compiler ships only in
AMD's account-gated Ryzen AI Software installer. So you can run a *pre-compiled*
PHX embedding model today; to compile your own you need that installer.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .timeouts import PROBE_TIMEOUT

# Python that the AMD cp312 wheels require.
REQUIRED_PY = "3.12"
AMD_INDEX = "https://pypi.amd.com/ryzenai_llm/1.7.1/linux/simple/"
# Bound for the `embed-setup` install subprocess (cli.cmd_embed_setup, which
# imports this like it imports AMD_INDEX -- one home for install facts, #94).
# The install is legitimately long (resolves + fetches the VitisAI wheel set;
# measured minutes on this machine), so the bound is generous, not short -- the
# point is that a hung resolver/mirror must end as "install failed: pip did not
# finish within 600 s" instead of an `embed-setup` that hangs forever (#99).
INSTALL_TIMEOUT = 600
AMD_PKGS = [
    "onnxruntime-vitisai",        # the VitisAI EP build of onnxruntime
    "voe",                        # Vitis Overlay Engine: compiler + 4x4 kernels
    "ryzenai-dynamic-dispatch",   # dynamic dispatch (runtime kernels incl. PHX 4x4)
    "ryzenai-onnx-utils",         # ONNX preprocessing/partitioning helpers
    "onnxruntime-providers-ryzenai",
]


# --- subprocess marker protocol (#95): ONE home -------------------------------
#
# The generated scripts (built here and in runner.py, then run via `python -c`)
# report results by printing single-line markers on stdout/stderr; the parent
# parses them (probe_ep below, runner._parse_embed_run). The script text is a
# string template, so neither the type checker nor a text search can link the
# two halves -- writer AND reader must be built from these constants. A
# restated literal drifts silently: the parent then returns an empty embedding
# with error="" (the #95 defect).
#
# The wire strings themselves are protocol: they appear in temp scripts that
# already exist on disk and in recorded runs, so they are frozen here. A rename
# is a wire-format change, not a refactor, and must change writer, reader and
# tests/tests_embed stubs in one commit.
MARKER_EMBEDDING = "__EMB__"    # runner._parse_embed_run -> embedding JSON list
MARKER_ELAPSED_MS = "__MS__"    # runner._parse_embed_run -> wall-clock ms
MARKER_ERROR = "__ERR__"        # both parsers -> script-side error line
MARKER_TOKERR = "__TOKERR__"    # runner._parse_embed_run -> tokenizer error
MARKER_IDS = "__IDS__"          # runner._parse_embed_run -> tokenizer keys (EmbedResult.io)
MARKER_INPUTS = "__INPUTS__"    # runner._parse_embed_run -> model input names (EmbedResult.io)
MARKER_OUTPUTS = "__OUTPUTS__"  # runner._parse_embed_run -> model output names (EmbedResult.io)
MARKER_AVPS = "__AVPS__"        # probe_ep -> available providers
MARKER_SESSION = "__SESS__"     # probe_ep -> session providers

# What each parent-side parser consumes is NOT restated in a list here: the
# parser's own code is the single home of its vocabulary, and
# tests/test_marker_protocol.py derives it from the parser's AST (a
# hand-maintained tuple drifted from the parsers within one review).


def marker_payload(line: str, marker: str) -> str | None:
    """The payload a line carries for ``marker``, or None if it is not one.

    The wire form is ``<MARKER> <payload>`` (the writers' ``print(MARKER, x)``),
    so matching REQUIRES the delimiter: a log line that merely starts with the
    marker text (``__EMB__DEBUG ...``) is not the marker -- counting it as one
    would let a prefix collision disarm the parent-side loud failure (#95,
    review of #110). An empty-string return means the marker is present but
    carries no payload: unusable, and every caller must diagnose that rather
    than return it as a result.
    """
    stripped = line.strip()
    if stripped.startswith(marker + " "):
        return stripped[len(marker) + 1:].strip()
    if stripped == marker:
        return ""
    return None

# The EP-probe script fragment: the writer half of the probe channel. Kept at
# module level so probe_ep stays readable and so the linkage test can reach the
# writer without a device ('MODEL'/'CACHE' are replaced with real paths by the
# caller before execution).
_EP_PROBE_FRAGMENT = (
    "import onnxruntime as ort, os\n"
    "avps = ort.get_available_providers()\n"
    f"print({MARKER_AVPS!r}, ','.join(avps))\n"
    "so = ort.SessionOptions()\n"
    "so.add_session_config_entry('dd_root', os.environ['DD_ROOT'])\n"
    "ok=False; msg=''\n"
    "try:\n"
    "    s = ort.InferenceSession('TINY', so, providers=['VitisAIExecutionProvider'],\n"
    "        provider_options=[{'config_file':'','cache_dir':'CACHE'}])\n"
    f"    print({MARKER_SESSION!r}, ','.join(s.get_providers())); ok=True\n"
    "except Exception as e:\n"
    f"    msg = str(e); print({MARKER_ERROR!r}, msg[:600])\n"
)


@dataclass
class EpProbe:
    vitisai_available: bool      # EP listed by onnxruntime.get_available_providers()
    session_initialized: bool    # EP created a session against the live NPU
    providers: list[str]
    compile_supported: bool      # whether at-runtime compilation is available
    messages: list[str]
    deployment_only: bool


def find_python312() -> str | None:
    """Find a CPython 3.12 interpreter (system or uv-managed)."""
    if (3, 12) == (sys.version_info.major, sys.version_info.minor):
        return sys.executable
    # S607 (#96): resolve the system candidate ONCE via shutil.which, probe
    # AND return that absolute path. The old shape probed the bare
    # `python3.12` and returned it bare, re-racing $PATH on every downstream
    # invocation -- the interpreter that was validated and the one that
    # later ran could be different binaries. which() -> None is the
    # "candidate absent" arm the OSError catch used to surface (#101).
    system_py = shutil.which("python3.12")
    if system_py:
        try:
            out = subprocess.run([system_py, "--version"], capture_output=True,  # noqa: S603 -- argv[0]=shutil.which('python3.12') absolute (S607 pass) + a fixed --version probe
                                 text=True, timeout=PROBE_TIMEOUT)
            version = (out.stdout + out.stderr).strip().split(" ")[-1]
            if version.startswith("3.12"):
                return system_py
        except (OSError, subprocess.SubprocessError):
            # Missing binary (OSError) or a hung probe (SubprocessError) means
            # "this candidate does not exist usefully" -- the uv lookup below is
            # the degrade. A broken python3.12 that raises anything else is a bug
            # worth seeing (#101).
            pass
    # uv-managed
    uv = shutil.which("uv")
    if uv:
        try:
            # S607 (#96): `uv` was already resolved to an absolute path above
            # -- invoke THAT, not the bare name (which would re-race $PATH
            # and let a decoy `uv` answer for the real one).
            base = subprocess.run([uv, "python", "dir"],  # noqa: S603 -- argv[0]=shutil.which('uv') absolute (S607 pass) + fixed `python dir` subcommand
                                  capture_output=True, text=True, timeout=PROBE_TIMEOUT).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            # Missing uv (OSError) or a hung probe (SubprocessError) means
            # "no usable uv": fall through to the default search dir (#101).
            base = ""
        base = base or os.path.expanduser("~/.local/share/uv/python")  # noqa: PTH111  -- Path.home() raises in arbitrary-uid containers (no $HOME, uid absent from passwd); os.path keeps the literal `~` and the glob below finds nothing, the pre-#96 degrade (pinned in tests/test_embed.py)
        for p in sorted(str(p) for p in Path(base).glob("cpython-3.12*/bin/python3.12")):
            return p
    return None


def site_packages_of(python: str) -> str | None:
    try:
        out = subprocess.run([python, "-c", "import site;print(site.getsitepackages()[0])"],  # noqa: S603 -- argv[0]=the validated interpreter path (find_python312 output), fixed `-c` site-probe script
                             capture_output=True, text=True, timeout=PROBE_TIMEOUT).stdout.strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None   # unprovable interpreter -> caller treats stack as absent


def lib_dirs(site: str) -> list[str]:
    """The directories that must be on LD_LIBRARY_PATH for the EP to load."""
    return [
        str(Path(site) / "voe" / "lib"),
        str(Path(site) / "onnxruntime" / "capi"),
        str(Path(site) / "ryzenai_dynamic_dispatch" / "lib"),
    ]


def ep_env(python: str) -> dict[str, str]:
    """Build the environment (LD_LIBRARY_PATH + DD_ROOT) needed for the EP."""
    site = site_packages_of(python) or ""
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs(site) + [env.get("LD_LIBRARY_PATH", "")])
    env["DD_ROOT"] = str(Path(site) / "ryzenai_dynamic_dispatch")
    return env


def probe_ep(python: str | None = None) -> EpProbe:
    """Instantiate the VitisAI EP against the live NPU and report the result.

    This is the headline check: it proves whether the NPU execution provider
    initializes on *this* hardware. Safe to call as any user with device access
    (the memlock fix from ``xdna-npu enable`` should be applied first).
    """
    python = python or find_python312()
    msgs: list[str] = []
    if not python:
        msgs.append(f"No CPython {REQUIRED_PY} found (the AMD wheels are cp312). "
                    f"Install one: `uv python install {REQUIRED_PY}` or your distro's python3.12.")
        return EpProbe(False, False, [], False, msgs, False)

    site = site_packages_of(python)
    not_installed = not site or not (Path(site) / "voe").is_dir()

    if not_installed:
        if not site:
            msgs.append(f"Unable to find site-packages directory for {python}")
        else:
            msgs.append(f"AMD VitisAI stack not installed in this interpreter site-packages directory ({site}). Run "
                        "`xdna-npu embed-setup` (or see README) to install it from pypi.amd.com.")
        return EpProbe(False, False, [], False, msgs, False)

    env = ep_env(python)
    tmp = tempfile.mkdtemp(prefix="xdna-probe-")
    probe = _EP_PROBE_FRAGMENT
    # build a tiny throwaway model in-process first
    setup = (
        "import numpy as np, onnx\n"
        "from onnx import helper, TensorProto\n"
        "W=helper.make_tensor('w',TensorProto.FLOAT,[16,8],np.ones(128,dtype=np.float32))\n"
        "B=helper.make_tensor('b',TensorProto.FLOAT,[8],np.zeros(8,dtype=np.float32))\n"
        "X=helper.make_tensor_value_info('x',TensorProto.FLOAT,[8,16])\n"
        "Y=helper.make_tensor_value_info('y',TensorProto.FLOAT,[8,8])\n"
        "g=helper.make_graph([helper.make_node('MatMul',['x','w'],['t']),helper.make_node('Add',['t','b'],['y'])],'g',[X],[Y],[W,B])\n"
        "m=helper.make_model(g,opset_imports=[helper.make_opsetid('',13)]); m.ir_version=9\n"
        "onnx.save(m,'MODEL')\n"
    )
    script = (setup + probe).replace("'MODEL'", repr(str(Path(tmp) / "tiny.onnx"))) \
                            .replace("'CACHE'", repr(str(Path(tmp) / "ep-cache")))
    try:
        try:
            proc = subprocess.run([python, "-c", script],  # noqa: S603 -- argv[0]=validated interpreter, `-c` script is an in-process literal (EP probe fragment), args are local tmp paths
                                  capture_output=True, text=True, env=env, timeout=240)
        except subprocess.TimeoutExpired:
            msgs.append(f"EP probe timed out after 240 s (VitisAI EP hung under {python}?).")
            return EpProbe(False, False, [], False, msgs, False)
        out = proc.stdout + proc.stderr
        avps = []
        sess_providers: list[str] = []
        err = ""
        for line in out.splitlines():
            payload = marker_payload(line, MARKER_AVPS)
            if payload is not None:
                avps = [p.strip() for p in payload.split(",") if p.strip()]
                continue
            payload = marker_payload(line, MARKER_SESSION)
            if payload is not None:
                sess_providers = [p.strip() for p in payload.split(",") if p.strip()]
                continue
            payload = marker_payload(line, MARKER_ERROR)
            if payload is not None:
                err = payload or f"{MARKER_ERROR} marker carried no message"
        vitisai = "VitisAIExecutionProvider" in avps
        initialized = "VitisAIExecutionProvider" in sess_providers
        deploy_only = "deployment only installation" in err.lower() or "deployment only" in out.lower()
        compile_supported = initialized and not deploy_only
        if not (avps or sess_providers or err):
            msgs.append(f"probe produced NO protocol markers (exit {proc.returncode}): "
                        "the result is inconclusive -- the probe script died before "
                        "reporting anything (possible writer/reader protocol mismatch). "
                        "Raw output follows.")
        msgs.append(out.strip()[-1200:])
        if err and not initialized:
            msgs.append(f"EP error: {err[:400]}")
        if deploy_only:
            msgs.append("Note: this is the deployment-only build (cannot compile models "
                        "at runtime). Pre-compiled PHX models run; compiling your own needs "
                        "AMD's account-gated Ryzen AI installer.")
        return EpProbe(vitisai, initialized, sess_providers or avps, compile_supported,
                       msgs, deploy_only)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    # Demo entry: prints the probe then its raw messages. The one-line summary
    # used to be a module-level status_line() with no other caller (cli.py renders
    # EpProbe its own way), so it is inlined here rather than exported.
    p = probe_ep()
    print("vitisai: " + " ".join([
        "ep_available=" + ("yes" if p.vitisai_available else "no"),
        "ep_init_on_npu=" + ("yes" if p.session_initialized else "no"),
        "compile=" + ("yes" if p.compile_supported
                      else ("deployment_only" if p.deployment_only else "no")),
    ]))
    for m in p.messages:
        print(m)
