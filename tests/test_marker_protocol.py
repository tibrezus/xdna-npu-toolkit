"""Marker-protocol tests (#95): writer/reader linkage and the loud failure.

The generated scripts report results by printing single-line markers on the
subprocess streams; the parent parses them back out. The vocabulary is defined
exactly once, in ``xdna_npu/embed.py`` (the protocol's one home). Before #95
the writer and reader halves were spelled independently, so renaming the writer
left every test green while ``run_on_npu`` returned an empty embedding with
``error=""`` -- a silently wrong result. These tests pin the linkage.

Method:
  * Round trips EXECUTE the writer half -- the run-channel scripts' marker
    print lines with their inputs stubbed, and the EP-probe fragment as REAL
    control flow under a fake ``onnxruntime`` (its own try/except decides
    which markers print) -- and feed the bytes produced to the real parent
    parser. The parser input is never a restatement of the writer.
  * Linkage is derived, not hand-maintained: each parser's marker vocabulary
    is read from the parser's own AST, and each writer's emissions from the
    generated script's string constants (comments are not AST nodes, so prose
    in a comment cannot vouch for an emission). BOTH directions are asserted:
    a marker parsed by nobody is dead protocol; a marker emitted by nobody is
    a desync.
"""

from __future__ import annotations  # PEP 604 unions at lines 40/104 are EVALUATED
# at def time on 3.9, the declared floor (#138): the suite must COLLECT on the floor,
# not just the shipped packages.
import ast
import inspect
import io
import json
import subprocess
import sys
import types
from contextlib import redirect_stdout, suppress
from pathlib import Path

import pytest

from xdna_npu import embed, stack, runner
from xdna_npu.runner import EmbedResult


def _proc(stdout: str, returncode: int | None = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=["x"], returncode=returncode,
                                       stdout=stdout, stderr="")


def _marker_values() -> dict[str, str]:
    """Every wire marker the protocol home declares."""
    return {n: getattr(embed, n) for n in dir(embed) if n.startswith("MARKER_")}


def _markers_read_by(func) -> dict[str, str]:
    """The marker constants a parser feeds to the matcher, read from its own
    AST (the second argument of each ``marker_payload`` call).

    This is what makes a reader's vocabulary undriftable: there is no
    hand-maintained list to forget -- the parser IS the list. Restating a
    literal at a call site removes the constant from the derivation and fails
    the converse linkage test."""
    consts = set()
    for node in ast.walk(ast.parse(inspect.getsource(func))):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "marker_payload"
                and len(node.args) == 2 and isinstance(node.args[1], ast.Name)):
            consts.add(node.args[1].id)
    return {n: getattr(embed, n) for n in sorted(consts)}


def _string_constants(script: str) -> set[str]:
    """String literals in generated-script source. Comments are not AST nodes,
    so a marker mentioned only in a # comment does NOT count as emitted."""
    return {n.value for n in ast.walk(ast.parse(script))
            if isinstance(n, ast.Constant) and isinstance(n.value, str)}


# The run-channel writers as the runner builds them (deterministic paths; the
# tokenizer builder is given an explicit models_dir so the text is stable).
RUN_WRITERS = "\n".join([
    runner._cpu_embed_script("/tmp/fake/model.onnx", None),
    runner._tokenizer_run_script(runner.EmbedConfig(models_dir=Path("/cfg"),
                                                    model_name="m")),
    runner._npu_session_script("/m.onnx", "/v.json", "/cache", "/site"),
])


class _Arr:
    """Stand-in for a tokenizer tensor: only .tolist() is exercised."""

    def __init__(self, v):
        self.v = v

    def tolist(self):
        return self.v


class _FakeSessionOptions:
    def add_session_config_entry(self, *a):
        pass


class _FakeSession:
    def get_providers(self):
        return ["VitisAIExecutionProvider"]


def _exec_probe_fragment(monkeypatch, session_error: str | None) -> str:
    """Execute embed's probe fragment as REAL control flow: a fake
    onnxruntime module is injected and InferenceSession succeeds or raises,
    so the fragment's own try/except decides which markers are printed --
    exactly as the subprocess would."""
    fake = types.ModuleType("onnxruntime")
    fake.get_available_providers = lambda: ["VitisAIExecutionProvider",
                                            "CPUExecutionProvider"]
    fake.SessionOptions = _FakeSessionOptions
    if session_error is None:
        fake.InferenceSession = lambda *a, **k: _FakeSession()
    else:
        def _raise(*a, **k):
            raise RuntimeError(session_error)
        fake.InferenceSession = _raise
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    monkeypatch.setenv("DD_ROOT", "/fake-dd")
    out = io.StringIO()
    with redirect_stdout(out):
        exec(embed._EP_PROBE_FRAGMENT, {})
    return out.getvalue()


def _emit_lines(script: str, values: dict) -> str:
    """Execute the marker-emitting print lines of a generated script and
    return exactly what the subprocess would have printed on stdout.

    A line runs only if it carries a marker VALUE (never a restated literal
    in the harness). The scripts mark failures with ``raise SystemExit(2)``
    after the error line; that exit is the subprocess's, not this harness's,
    so it is caught."""
    markers = set(_marker_values().values())
    out = io.StringIO()
    glb = {"json": json, **values}
    with redirect_stdout(out):
        for line in script.splitlines():
            if any(m in line for m in markers):
                with suppress(SystemExit):
                    exec(line.strip(), glb)
    return out.getvalue()


# ── round trips: writer output -> parent parser ─────────────────────────────

def test_cpu_writer_reader_round_trip():
    """The CPU script's own emitted bytes parse back into vector + ms + no
    error. This is the pair whose drift was measured in #95."""
    script = runner._cpu_embed_script("/tmp/fake/model.onnx", None)
    printed = _emit_lines(script, {"emb": [0.1, 0.2, 0.3], "dt": 12.456})
    assert printed == "__EMB__ [0.1, 0.2, 0.3]\n__MS__ 12.46\n", printed

    res = runner._parse_embed_run(_proc(printed), "t", device="CPU")
    assert res.embedding == [0.1, 0.2, 0.3] and res.dim == 3
    assert res.ms == 12.46 and res.error == "", res.error


def test_error_channels_round_trip():
    """__TOKERR__/__ERR__ carry the script's own diagnosis into the parsed
    error; __IDS__/__INPUTS__/__OUTPUTS__ carry the model-I/O diagnostics
    into EmbedResult.io."""
    printed = _emit_lines(
        runner._tokenizer_run_script(runner.EmbedConfig(model_name="m")),
        {"e": OSError("tokenizer.json missing"),
         "enc": {"input_ids": _Arr([7, 9])}})
    assert printed == '__IDS__ {"input_ids": [7, 9]}\n__TOKERR__ tokenizer.json missing\n', printed
    res = runner._parse_embed_run(_proc(printed), "t", device="CPU")
    assert res.error == "tokenizer error: tokenizer.json missing", res.error
    assert res.io == {"tokenizer_keys": ["input_ids"]}, res.io

    fake_session = type("S", (), {
        "get_inputs": lambda self: [type("I", (), {"name": "input_ids"})()],
        "get_outputs": lambda self: [type("O", (), {"name": "last_hidden_state"})()],
    })()
    printed = _emit_lines(
        runner._npu_session_script("/m.onnx", "/v.json", "/cache", "/site"),
        {"e": RuntimeError("boom"), "s": fake_session})
    assert printed == ("__ERR__ custom_op: boom\n"
                       "__INPUTS__ input_ids\n"
                       "__OUTPUTS__ last_hidden_state\n"), printed
    res = runner._parse_embed_run(_proc(printed), "t", device="NPU")
    assert res.error == "custom_op: boom", res.error
    assert res.io == {"model_inputs": ["input_ids"],
                      "model_outputs": ["last_hidden_state"]}, res.io


def test_ep_probe_success_round_trip(monkeypatch, tmp_path):
    """probe_ep parses the bytes its own probe fragment emits -- executed as
    real control flow, session succeeding -- with a stubbed subprocess and no
    device. Success emits no __ERR__ line."""
    (tmp_path / "voe").mkdir()
    monkeypatch.setattr(stack, "site_packages_of", lambda py: str(tmp_path))
    printed = _exec_probe_fragment(monkeypatch, session_error=None)
    assert printed == ("__AVPS__ VitisAIExecutionProvider,CPUExecutionProvider\n"
                       "__SESS__ VitisAIExecutionProvider\n"), printed

    monkeypatch.setattr(embed.subprocess, "run", lambda *a, **k: _proc(printed))
    p = embed.probe_ep(python="python3.12")
    assert p.vitisai_available and p.session_initialized
    assert p.providers == ["VitisAIExecutionProvider"]
    assert p.compile_supported and not p.deployment_only
    assert not any(m.startswith("EP error") for m in p.messages), p.messages


def test_ep_probe_session_failure_round_trip(monkeypatch, tmp_path):
    """The probe's error channel is real: the fragment's own except branch
    prints __ERR__ and probe_ep must surface it -- session not initialized,
    message in messages. (Before the #110 review this channel was exercised
    only by a success-shaped run that ALSO carried a dummy __ERR__, so
    deleting the __ERR__ reader branch left the whole suite green.)"""
    (tmp_path / "voe").mkdir()
    monkeypatch.setattr(stack, "site_packages_of", lambda py: str(tmp_path))
    printed = _exec_probe_fragment(monkeypatch, session_error="boom: device busy")
    assert "__ERR__ boom: device busy" in printed, printed
    assert "__SESS__" not in printed, printed

    monkeypatch.setattr(embed.subprocess, "run", lambda *a, **k: _proc(printed))
    p = embed.probe_ep(python="python3.12")
    assert p.vitisai_available, p.messages   # AVPS is independent of the session
    assert not p.session_initialized
    assert not p.compile_supported
    assert any("EP error: boom: device busy" in m for m in p.messages), p.messages


# ── linkage: derived from the parsers' own AST, both directions ──────────────

def test_linkage_every_parsed_marker_is_emitted_by_its_writers():
    """Every marker a parser's own AST references must appear as a string
    literal in its channel's generated scripts. Restating the literal inside
    the parser shrinks its AST vocabulary and fails the converse test below;
    deleting or renaming a writer's emission fails here."""
    for name, value in _markers_read_by(runner._parse_embed_run).items():
        assert value in _string_constants(RUN_WRITERS), \
            f"reader parses {name}={value!r} but no run-channel writer emits it as code"
    for name, value in _markers_read_by(embed.probe_ep).items():
        assert value in _string_constants(embed._EP_PROBE_FRAGMENT), \
            f"probe reader parses {name}={value!r} but the probe writer does not emit it"


def test_linkage_no_writer_emits_a_marker_no_reader_parses():
    """The converse -- and the dead-protocol guard: a marker emitted by a
    writer but parsed by nobody is dead protocol (the ids/inputs/outputs
    markers were exactly this before the #110 review). Adding a marker to a
    writer without a reader, or deleting a reader's branch, fails here."""
    declared = _marker_values()

    run_parsed = set(_markers_read_by(runner._parse_embed_run))    # constant NAMES
    emitted = {name for name, wire in declared.items()
               if wire in _string_constants(RUN_WRITERS)}
    assert emitted <= run_parsed, \
        f"run-channel writers emit {sorted(emitted - run_parsed)} " \
        f"but _parse_embed_run parses none of them"

    probe_parsed = set(_markers_read_by(embed.probe_ep))           # constant NAMES
    emitted = {name for name, wire in declared.items()
               if wire in _string_constants(embed._EP_PROBE_FRAGMENT)}
    assert emitted <= probe_parsed, \
        f"probe writer emits {sorted(emitted - probe_parsed)} but probe_ep parses none of them"


# ── loud failure: the defect the unlinked literals enabled ──────────────────

def test_missing_marker_is_loud_not_silently_empty():
    """Exit 0 with NO marker at all: writer and reader have drifted (or the
    script died before printing). Must surface as an error -- before #95 this
    returned an empty embedding with error="", masquerading as success."""
    res = runner._parse_embed_run(_proc("warmup done\nall good\n"), "t", device="NPU")
    assert res.embedding is None and res.dim == 0
    assert res.error, "protocol produced nothing yet was reported as success"
    assert embed.MARKER_EMBEDDING in res.error, res.error


@pytest.mark.parametrize("line", [
    "__EMB__ ",                     # delimiter but empty payload
    "__EMB__",                      # bare marker, no payload at all
    "__EMB__ not-json",             # truncated / not JSON
    "__EMB__ []",                   # empty embedding
    "__EMB__ null",                 # JSON null
    "__EMB__ 1",                    # scalar JSON (used to TypeError on len())
    '__EMB__ ["a", "b"]',           # non-numeric elements
    '__EMB__DEBUG {"x": 1}',        # prefix collision: NOT a marker, must not disarm
])
def test_unusable_embedding_is_loud_not_silent(line):
    """Every way an __EMB__-ish line can arrive without a usable vector must
    produce a diagnosed error. The pre-review contract ('marker seen but
    malformed stays quiet') returned dim 0 with error="" and exit 0 -- the
    silent-corruption path this closes; test_runner_enable.py carries the
    same tightened contract on the parser's own tests."""
    res = runner._parse_embed_run(_proc(line), "t", device="CPU")
    assert res.embedding is None and res.dim == 0, res
    assert res.error, f"{line!r} was accepted silently"


@pytest.mark.parametrize("line", ["__ERR__DEBUG boom", "__TOKERR__DEBUG x"])
def test_prefix_collisions_do_not_become_spurious_errors(line):
    """A collided log line must be ignored, not parsed into a diagnosis: the
    old startswith() matching turned '__TOKERR__DEBUG x' into 'tokenizer
    error: DEBUG x' -- an error the script never made."""
    res = runner._parse_embed_run(_proc(line), "t", device="CPU")
    assert res.ms == 0.0 and res.embedding is None, res
    # the mismatch fired -- not a diagnosis the script never made (the tail
    # legitimately echoes the collided line, so assert on the diagnosis text)
    assert "writer/reader protocol mismatch" in res.error, res.error
    assert "tokenizer error" not in res.error, res.error


# ── golden text: the refactor is provably behaviour-preserving ───────────────

def test_generated_scripts_are_byte_identical():
    """Golden text for every generated script. The #95 refactor claimed
    byte-identical rendering but only asserted the scripts' stdout; this
    makes the claim true and keeps it true -- any byte drifting into a script
    template (marker spellings included) fails here, independently of what
    the runtime happens to print."""
    assert runner._cpu_embed_script("/tmp/fake/model.onnx", None) == CPU_GOLDEN
    assert runner._tokenizer_run_script(
        runner.EmbedConfig(models_dir=Path("/cfg"), model_name="m")) == TOK_GOLDEN
    assert runner._npu_session_script("/m.onnx", "/v.json", "/cache", "/site") == NPU_GOLDEN
    assert embed._EP_PROBE_FRAGMENT == FRAG_GOLDEN


def test_cpu_script_bare_model_name_gets_the_cwd_as_tokenizer_dir(monkeypatch, tmp_path):
    """PTH120/PTH100 trap pin (#96 pathlib pass): for a bare, cwd-relative model
    path, dirname(abspath(name)) is the CWD, and the generated script must
    embed THAT absolute string -- a naive ``Path(name).parent`` would render
    ``'.'`` (relative, breaks if the child ever runs elsewhere), and a
    ``resolve()`` rewrite would swap in a symlink-resolved root (runner's
    ``os.path.abspath`` normalises lexically and never resolves symlinks, so
    CPU_GOLDEN stays stable even where /tmp is a symlink). The
    explicit-tokenizer-dir arm must keep passing through untouched."""
    monkeypatch.chdir(tmp_path)
    script = runner._cpu_embed_script("bare.onnx", None)
    tok_line = next(ln for ln in script.splitlines()
                    if "from_pretrained" in ln)
    assert tok_line == f"tok = AutoTokenizer.from_pretrained('{tmp_path}')", tok_line
    assert "AutoTokenizer.from_pretrained('/tok')" in \
        runner._cpu_embed_script("/m.onnx", "/tok")


def test_cpu_script_tokenizer_dir_keeps_symlink_and_normpath_semantics(tmp_path):
    """Pin for dirname(abspath(model)) in _cpu_embed_script (#96 review round
    1: the pathlib pass had swapped in Path.absolute(), which does NOT match
    abspath -- abspath normalises lexically, consuming ``..`` and never
    resolving symlinks). Both pathlib alternatives render differently and are
    pinned apart through one symlinked layout:
    - ``<link>/../model.onnx`` (link -> real/deep) renders ``<m3>``: abspath
      consumes ``..`` lexically. ``resolve()`` resolves the symlink FIRST
      (``..`` then climbs out of real/ -> ``<m3>/real``) and ``absolute()``
      keeps ``..`` verbatim (``<m3>/link/..``) -- three distinct strings, so
      each mutation fails the first assert with the wrong dir named.
    - ``<link>/model.onnx`` renders ``<link>``, never the target -- the
      resolve() arm, bitten separately from the ``..`` arm above.
    (chdir into a symlink could never bite: os.getcwd/Path.absolute()
    canonicalize -- the hazard is built into the input instead.)"""
    def tok_line(script: str) -> str:
        return next(ln for ln in script.splitlines() if "from_pretrained" in ln)

    m3 = tmp_path / "m3"
    deep = m3 / "real" / "deep"
    deep.mkdir(parents=True)
    link = m3 / "link"
    link.symlink_to(deep, target_is_directory=True)

    script = runner._cpu_embed_script(str(link / ".." / "model.onnx"), None)
    assert tok_line(script) == f"tok = AutoTokenizer.from_pretrained('{m3}')", \
        tok_line(script)
    script = runner._cpu_embed_script(str(link / "model.onnx"), None)
    assert tok_line(script) == f"tok = AutoTokenizer.from_pretrained('{link}')", \
        tok_line(script)


CPU_GOLDEN = (
    "\n"
    "import sys, time, json, numpy as np\n"
    "from transformers import AutoTokenizer\n"
    "import onnxruntime as ort\n"
    "\n"
    "text = sys.argv[1]\n"
    "tok = AutoTokenizer.from_pretrained('/tmp/fake')\n"
    "enc = tok([text], padding='max_length', truncation=True, max_length=128, return_tensors='np')\n"
    "s = ort.InferenceSession('/tmp/fake/model.onnx', providers=['CPUExecutionProvider'])\n"
    "feeds = {k: v for k, v in enc.items() if k in {i.name for i in s.get_inputs()}}\n"
    "t0 = time.perf_counter()\n"
    "out = s.run(None, feeds)\n"
    "dt = (time.perf_counter() - t0) * 1000\n"
    "\n"
    "out_by = dict(zip([o.name for o in s.get_outputs()], out))\n"
    "mask = feeds.get('attention_mask')\n"
    "# Masked mean-pool over token states (the standard sentence-transformers recipe).\n"
    "# We deliberately ignore a raw BERT 'pooler' output: on a base (non-sentence-\n"
    "# tuned) model it is dominated by the [CLS] train-head and produces near-identical\n"
    "# vectors for any input, which is useless for similarity/RAG.\n"
    "h = out_by['last_hidden_state'][0].astype(float)  # (seq, dim)\n"
    "m = mask[0].astype(float).reshape(-1, 1)            # (seq, 1)\n"
    "emb = (h * m).sum(0) / (m.sum() + 1e-9)\n"
    "emb = (emb / (np.linalg.norm(emb) + 1e-12)).tolist()\n"
    "print('__EMB__', json.dumps(emb))\n"
    "print('__MS__', round(dt, 2))\n"
)

TOK_GOLDEN = (
    "import sys, json\n"
    "tok_dir = '/cfg/m/tokenizer'\n"
    "text = sys.argv[1] if len(sys.argv)>1 else ''\n"
    "try:\n"
    "    from transformers import AutoTokenizer\n"
    "    tok = AutoTokenizer.from_pretrained(tok_dir)\n"
    "    enc = tok(text, padding='max_length', truncation=True, max_length=128, return_tensors='np')\n"
    "    import numpy as np\n"
    "    print('__IDS__', json.dumps({k: v.tolist() for k,v in enc.items()}))\n"
    "except Exception as e:\n"
    "    print('__TOKERR__' + ' ' + str(e)[:300])\n"
)

NPU_GOLDEN = (
    "\n"
    "import os, time, numpy as np, onnxruntime as ort\n"
    "so = ort.SessionOptions()\n"
    'so.add_session_config_entry("dd_root", os.environ["DD_ROOT"])\n'
    'so.add_session_config_entry("dd_cache", \'/cache\')\n'
    "try:\n"
    "    so.register_custom_ops_library('/site/voe/lib/libcustom_op_library.so')\n"
    "except Exception as e:\n"
    "    print('__ERR__' + \" custom_op: \" + str(e)[:300]); raise SystemExit(2)\n"
    "s = ort.InferenceSession('/m.onnx', so,\n"
    '    providers=["VitisAIExecutionProvider"],\n'
    '    provider_options=[{"config_file": \'/v.json\', "cache_dir": \'/cache\', "enable_preemption":"0"}])\n'
    "# A compiled embedding model's I/O names are model-specific; expose them.\n"
    "print('__INPUTS__', \",\".join(i.name for i in s.get_inputs()))\n"
    "print('__OUTPUTS__', \",\".join(o.name for o in s.get_outputs()))\n"
)

FRAG_GOLDEN = (
    "import onnxruntime as ort, os\n"
    "avps = ort.get_available_providers()\n"
    "print('__AVPS__', ','.join(avps))\n"
    "so = ort.SessionOptions()\n"
    "so.add_session_config_entry('dd_root', os.environ['DD_ROOT'])\n"
    "ok=False; msg=''\n"
    "try:\n"
    "    s = ort.InferenceSession('TINY', so, providers=['VitisAIExecutionProvider'],\n"
    "        provider_options=[{'config_file':'','cache_dir':'CACHE'}])\n"
    "    print('__SESS__', ','.join(s.get_providers())); ok=True\n"
    "except Exception as e:\n"
    "    msg = str(e); print('__ERR__', msg[:600])\n"
)


# ── inconclusive probe: loud, not silent (#110 review finding 6) ─────────────

def test_probe_with_no_markers_is_loud(monkeypatch, tmp_path):
    """Exit 0 with zero markers: an inconclusive probe must SAY so, not sit
    silently at vitisai_available=False / session_initialized=False."""
    (tmp_path / "voe").mkdir()
    monkeypatch.setattr(stack, "site_packages_of", lambda py: str(tmp_path))
    monkeypatch.setattr(embed.subprocess, "run",
                        lambda *a, **k: _proc("harmless log line\n"))
    p = embed.probe_ep(python="python3.12")
    assert not p.vitisai_available and not p.session_initialized
    assert any("protocol markers" in m for m in p.messages), p.messages
    assert any("harmless log line" in m for m in p.messages), p.messages


def test_probe_prefix_collision_is_not_a_marker(monkeypatch, tmp_path):
    """__AVPS__DEBUG ... is a collided log line, not the AVPS marker: without
    the delimiter rule it 'listed' the provider and made the probe look
    conclusive when no real marker ever arrived."""
    (tmp_path / "voe").mkdir()
    monkeypatch.setattr(stack, "site_packages_of", lambda py: str(tmp_path))
    monkeypatch.setattr(embed.subprocess, "run", lambda *a, **k: _proc(
        "__AVPS__DEBUG VitisAIExecutionProvider\n"
        "__SESS__DEBUG VitisAIExecutionProvider\n"))
    p = embed.probe_ep(python="python3.12")
    assert not p.vitisai_available and not p.session_initialized
    assert any("protocol markers" in m for m in p.messages), p.messages


# ── wire stability ──────────────────────────────────────────────────────────

def test_wire_strings_unchanged():
    """The on-the-wire spellings are protocol, not style: temp scripts already
    on disk and recorded runs depend on them. Renaming a marker constant is a
    wire-format change and must fail this test loudly, never slip through."""
    assert embed.MARKER_EMBEDDING == "__EMB__"
    assert embed.MARKER_ELAPSED_MS == "__MS__"
    assert embed.MARKER_ERROR == "__ERR__"
    assert embed.MARKER_TOKERR == "__TOKERR__"
    assert embed.MARKER_IDS == "__IDS__"
    assert embed.MARKER_INPUTS == "__INPUTS__"
    assert embed.MARKER_OUTPUTS == "__OUTPUTS__"
    assert embed.MARKER_AVPS == "__AVPS__"
    assert embed.MARKER_SESSION == "__SESS__"


# ─── I/O marker payloads: the crash class (#95 round-3 findings) ───────────────


def test_ids_payload_must_be_a_json_object_not_any_iterable():
    """The writer emits `{key: token_ids}` (runner's `json.dumps({k: ...})`);
    the reader wants its KEYS. `list(json.loads(p))` accepted `[1, 2]`, so
    `io['tokenizer_keys']` became [1, 2] and cli.py's `', '.join(names)` raised
    TypeError INSIDE the error path -- a crash while reporting a crash.
    """
    for bad in ("[1, 2]", '"just-a-string"', "null", "42"):
        r = runner._parse_embed_run(_proc(f"__EMB__ [0.1]\n__IDS__ {bad}"),
                                    text="t", device="npu")
        assert r.io == {}, (bad, r.io)
        assert "unusable __IDS__ payload (not a JSON object" in r.error, (bad, r.error)
    r = runner._parse_embed_run(_proc('__EMB__ [0.1]\n__IDS__ {"input_ids": [1, 2]}'),
                                text="t", device="npu")
    assert r.io == {"tokenizer_keys": ["input_ids"]}, r.io
    assert r.error == "", r.error


def test_a_later_valid_marker_cannot_erase_an_earlier_corrupt_one():
    """One shared `io_problem` slot meant a VALID `__INPUTS__` after a corrupt
    `__IDS__` cleared the diagnosis, so the run reported error="" while its
    tokenizer metadata was garbage. One slot per channel: within a channel
    last-occurrence wins (a retry re-emits), across channels both survive."""
    r = runner._parse_embed_run(_proc("__EMB__ [0.1]\n__IDS__ not-json\n"
                                      "__INPUTS__ model_a,model_b"),
                                text="t", device="npu")
    assert "unusable __IDS__ payload" in r.error, r.error
    assert r.io.get("model_inputs") == ["model_a", "model_b"], r.io

    r = runner._parse_embed_run(_proc("__EMB__ [0.1]\n__IDS__ not-json\n"
                                      '__IDS__ {"input_ids": [1]}'),
                                text="t", device="npu")
    assert r.error == "", r.error          # same channel: the retry is the answer
    assert r.io == {"tokenizer_keys": ["input_ids"]}, r.io


def test_two_channels_both_report_when_both_are_corrupt():
    r = runner._parse_embed_run(_proc("__EMB__ [0.1]\n__IDS__ not-json\n"
                                      "__INPUTS__ ,,"),
                                text="t", device="npu")
    assert "unusable __IDS__ payload" in r.error, r.error
    assert "__INPUTS__ marker carried no names" in r.error, r.error


def test_non_finite_embedding_elements_are_a_payload_problem():
    """`json.loads("[NaN]")` succeeds in Python and NaN passes isinstance(v,
    float), so an embedding of NaN was silently returned as a valid vector.
    Downstream nothing can distinguish it, so the only honest place to say so
    is the payload diagnosis."""
    for bad in ("[NaN]", "[Infinity]", "[-Infinity]"):
        r = runner._parse_embed_run(_proc(f"__EMB__ {bad}"), text="t", device="npu")
        assert "elements must be finite numbers" in r.error, (bad, r.error)
        assert r.embedding is None, (bad, r.embedding)


def test_cli_prints_the_io_diagnostics_on_failure(monkeypatch, capsys):
    """The SOLE consumer of EmbedResult.io. An error path with no test is
    where the TypeError above hid: `', '.join(names)` is given the reader's
    coerced key strings, and the diagnostics must actually reach the user."""
    from xdna_npu import cli as npu_cli
    bad = EmbedResult(text="t", device="npu", embedding=None, dim=0, ms=0.0,
                      error="boom",
                      io={"tokenizer_keys": ["input_ids"],
                          "model_inputs": ["input_text"]})
    monkeypatch.setattr(npu_cli, "run_on_npu", lambda *a, **k: bad)
    # Built from the parser, not typed by hand: every flag the command reads
    # must exist, and a hand-written Namespace is what let `--models-dir`
    # (#103) break this test with an AttributeError instead of a real failure.
    args = npu_cli.build_parser().parse_args(["embed-run", "hi", "--model", "m"])
    rc = npu_cli.cmd_embed_run(args)
    out = capsys.readouterr().out
    assert rc == 1, rc
    assert "boom" in out, out
    assert "tokenizer_keys: input_ids" in out, out
    assert "model_inputs: input_text" in out, out


def test_no_writer_hardcodes_a_marker_wire_string():
    """One home, in the direction the other linkage tests cannot see.

    `test_linkage_every_parsed_marker_is_emitted_by_its_writers` inspects the
    RENDERED script text, so a builder that hardcodes `'__EMB__'` instead of
    interpolating `MARKER_EMBEDDING` still passes -- the wire bytes are there,
    the single home is not. That is the regression #95 exists to prevent, so
    the builder's own SOURCE is scanned.

    Two ways this guard was itself wrong, both the defect class it guards:
      * exact-value equality (`v in consts`) missed an inline hardcode, because
        in a template the marker sits INSIDE a longer string (`"print('__EMB__')"`)
        -- so every code string constant is now substring-matched;
      * subtracting the home's own definition VALUES made the scan a NO-OP for
        `embed.py` (its definitions ARE all the wire values). Exclusion is now
        by AST NODE IDENTITY of the `MARKER_* = "..."` assignments, so only
        those exact nodes are exempt, plus docstring nodes: prose that MENTIONS
        a marker neither certifies nor convicts, and is discarded from the AST
        first -- the same rule check_doc_citations.py applies when it refuses
        to let prose resolve a citation.
    """
    wire = {getattr(embed, name) for name in dir(embed)
            if name.startswith("MARKER_") and isinstance(getattr(embed, name), str)}

    def docstring_nodes(tree):
        out = set()
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                     ast.AsyncFunctionDef)):
                continue
            body = node.body
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                out.add(id(body[0].value))
        return out

    offenders = {}
    for mod in (runner, embed):
        tree = ast.parse(inspect.getsource(mod))
        exempt = docstring_nodes(tree)
        for n in tree.body:
            if (isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
                    and isinstance(n.value.value, str)
                    and len(n.targets) == 1
                    and isinstance(n.targets[0], ast.Name)
                    and n.targets[0].id.startswith("MARKER_")):
                exempt.add(id(n.value))
        hit = []
        for c in ast.walk(tree):
            if (isinstance(c, ast.Constant) and isinstance(c.value, str)
                    and id(c) not in exempt):
                hit += [w for w in wire if w in c.value]
        if hit:
            offenders[mod.__name__] = sorted(set(hit))
    assert not offenders, (
        "a marker wire string appears in code (not a MARKER_* definition, not "
        f"prose), so that site forked the one home: {offenders}")


def test_non_finite_elapsed_ms_is_a_payload_problem():
    """The embedding channel rejects NaN; the timing channel accepted `__MS__
    nan`/`inf` because float() succeeds on them -- an inconsistent contract
    across one protocol, and an elapsed time of NaN ends up formatted into
    reports as if it were measured."""
    for bad in ("nan", "inf", "-inf"):
        r = runner._parse_embed_run(_proc(f"__EMB__ [0.1]\n__MS__ {bad}"),
                                    text="t", device="npu")
        assert "unusable __MS__ payload" in r.error, (bad, r.error)
