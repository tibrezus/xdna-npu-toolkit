"""Every BLE001 handler must RECORD the failure it catches, not silence it (#146).

Issue #146 enabled ``BLE001`` by adding a ``# noqa: BLE001 -- <reason>`` leaf
per site. A ``noqa`` is an ASSERTION ("this catch is broad on purpose, here is
why"), and an unbacked assertion is exactly the thing that rots: the day the
handler's body loses its record, the noqa still silences ruff and NOTHING
else notices. So each leaf has a matching contract test IN THIS FILE, and the
contract tested is the one the leaf's prose claims:

  engine/backends.py  _calibrate:  a backend that cannot be CONSTRUCTED,
                     or whose probe fails, or whose forward explodes, is
                     SKIPPED with the reason on stderr -- calibration must not
                     crash and must not degrade SILENTLY.
  engine/cli.py       _bench_one_inproc:  an unbuildable backend prints a row
                     carrying the reason, not a bare placeholder.
  engine/server.py    /health?deep, pool.get, worker.submit:  a failure is
                     the ANSWER (503/500) WITH the reason verbatim in the body;
                     a poisoned batch is TRANSPORTED to every awaiting caller.
  tests/test_errors.py _resolvable: an AST helper whose catch-ALL is the
                     lookup's own failure mode -- no contract, scoped by
                     decision prose, not by a test.

The tests are the MUTATION evidence for #146's claim, and the claim itself
was measured: silencing each handler's stderr line / body reason / future
transport leaves the PRE-EXISTING suite green for five of eight sites --
"the contract has no home" -- while three sites (backends 620, cli 253,
server 159) already had proven homes and are NOT duplicated here (this file
cites them instead). A test that re-pins a contract that already exists is
drift by duplication (#94: one home per fact).
"""
from __future__ import annotations

import json
import threading
import time
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from engine import backends, models, server as server_mod
from engine.auto import AutoBackend

REPO = Path(__file__).resolve().parents[1]


class _BoomBackend:
    """A backend whose every possible failure mode is armed at once.

    Construction succeeding while `embed` explodes is the shape the probes
    distinguish: _calibrate has TWO handlers (construct-time and probe-time)
    and a fake that fails only at construction cannot tell which one recorded
    the reason.
    """

    name = "boom"

    def __init__(self, spec):
        self.spec = spec

    def warmup(self):
        raise RuntimeError("warmup exploded")

    def embed(self, texts):
        raise RuntimeError(f"embed exploded {len(texts)}")

    @property
    def dim(self):
        return self.spec.dim or 384


def _serve(pool):
    """Start the real handler stack on a loopback port, return a client.

    The HTTP layer is what makes the SERVER handler tests honest: the claim
    is about the RESPONSE BODY an operator sees, so the tests drive
    `make_handler` through a real socket rather than calling private methods
    and asserting on internals they could bypass.
    """
    handler = server_mod.make_handler(pool, 4096, 32768)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05},
                        daemon=True)
    t.start()
    try:
        yield_client = HTTPConnection("127.0.0.1", port, timeout=10)
        yield_client._port = port
        yield_client._srv = srv
        yield_client._thread = t
        return yield_client
    except BaseException:
        srv.shutdown()
        raise


def _request(conn, method, path, body=None):
    payload = json.dumps(body).encode() if body is not None else None
    conn.request(method, path, body=payload,
                 headers={"Content-Type": "application/json"} if payload else {})
    resp = conn.getresponse()
    data = resp.read()
    return resp.status, json.loads(data) if data else {}


class _PoolStub:
    """Minimal stand-in for EnginePool: the handler only needs get(), the
    metrics snapshot fields, default_alias/backend and use_compile."""

    def __init__(self, get_boom=None, submit_boom=None, deep_boom=None):
        self.default_alias = "minilm"
        self.default_backend = "cpu"
        self.use_compile = False
        self.metrics = server_mod.Metrics()
        self._workers = {}
        self._get_boom = get_boom
        self._submit_boom = submit_boom
        self._deep_boom = deep_boom

    def get(self, alias, backend):
        if self._get_boom:
            raise RuntimeError("pool-get exploded")
        return _BoomWorker(self._submit_boom), models.REGISTRY["minilm"]


class _BoomWorker:
    def __init__(self, submit_boom=None):
        self._submit_boom = submit_boom

    def submit(self, texts):
        if self._submit_boom:
            raise RuntimeError("submit exploded")
        return np.zeros((len(texts), 384), np.float32), 1.0, len(texts)


# ─── engine/backends.py:636 -- probe-time failure of a built candidate ──────

def test_auto_probe_failure_names_the_candidate_and_the_error(monkeypatch, capsys):
    """backends.py's SECOND handler: a candidate that CONSTRUCTS but whose
    warmup/embed probe explodes must be skipped WITH the reason, exactly like
    the construct-time handler (whose reason the existing
    test_auto_falls_back_to_cpu_when_npu_breaks already pins -- not repeated
    here). Without this test, `except Exception as e:` + a bare `pass` keeps
    calibration green AND silent: the operator sees a cpu answer and cannot
    tell 'npu was tried and failed' from 'npu was never tried' -- the
    difference that decides whether to fix the stack.

    Mutation-proven: replacing the handler body with `pass` (no stderr write)
    fails this test; the suite without it stayed green (measured, #146)."""
    spec = models.REGISTRY["minilm"]
    monkeypatch.setattr(backends, "CpuBackend",
                        lambda spec_arg, **kw: _FakeProbe(spec_arg))
    monkeypatch.setattr(backends, "NpuBackend", lambda spec_arg: _BoomBackend(spec_arg))
    monkeypatch.setattr(backends, "npu_available", lambda: True)

    auto = AutoBackend(spec)
    auto.warmup()
    err = capsys.readouterr().err
    assert auto._choice == "cpu"
    assert "npu probe failed" in err, (
        "a candidate that builds but fails its probe was dropped SILENTLY: the "
        "reason+error must reach stderr so 'tried and broken' is distinguishable "
        "from 'never considered' -- the degrade-don't-silence contract BLE001's "
        "leaf at backends.py asserts"
    )
    assert "warmup exploded" in err, err


class _FakeProbe:
    """Cheap, always-usable cpu stand-in for the calibration loop.

    `slow=True` adds a sleep so calibration's timing keeps the OTHER candidate
    (existing tests use sleep=0.02 for exactly this); without it both measure
    ~0 ms and cpu wins the tie for reasons unrelated to what is under test.
    """

    def __init__(self, spec, slow=False):
        self.spec = spec
        self.slow = slow

    def warmup(self):
        pass

    def embed(self, texts):
        if self.slow:
            time.sleep(0.02)
        return np.zeros((len(texts), self.spec.dim or 384), np.float32)

    @property
    def dim(self):
        return self.spec.dim or 384


# ─── engine/backends.py:665 -- forward-time failure during real use ─────────

def test_auto_falls_back_to_cpu_with_the_reason_when_the_winner_breaks(monkeypatch, capsys):
    """The THIRD handler: calibration picked a winner, THEN its live forward
    exploded during embed(). The contract is two-part -- the caller still gets
    a CORRECT answer (cpu fallback, pinned by an existing test's shape check)
    AND the failure is RECORDED (the pool entry is dropped, `_choice` flips
    with a stderr line). A handler that only flips the choice leaves the operator
    with a silently-doubled cost and no diagnosis.

    Mutation-proven: silencing the stderr line keeps every PRE-EXISTING test
    green (measured, #146) while the operator loses the reason."""
    spec = models.REGISTRY["minilm"]
    monkeypatch.setattr(backends, "CpuBackend",
                        lambda spec_arg, **kw: _FakeProbe(spec_arg, slow=True))
    # the winner: builds + probes fine, explodes on real use. Arming is EXPLICIT
    # (calibration itself calls embed() three times, so a first-call arm would
    # fail the probe and cpu would win calibration for the wrong reason): the
    # factory hands back the instance, the test arms it AFTER warmup.
    built: dict[str, Winner] = {}

    class Winner:
        name = "npu"
        armed = False

        def __init__(self, spec_arg):
            self.spec = spec_arg

        def warmup(self):
            pass

        def embed(self, texts):
            if Winner.armed:
                raise RuntimeError("device refused")
            return np.zeros((len(texts), self.spec.dim or 384), np.float32)

        @property
        def dim(self):
            return self.spec.dim or 384

    def build_npu(spec_arg):
        built["npu"] = Winner(spec_arg)
        return built["npu"]

    monkeypatch.setattr(backends, "NpuBackend", build_npu)
    monkeypatch.setattr(backends, "npu_available", lambda: True)

    auto = AutoBackend(spec)
    auto.warmup()
    assert auto._choice == "npu", "the probe must still win calibration"
    assert built, "the npu candidate was never constructed"
    Winner.armed = True          # the live forward now explodes
    out = auto.embed(["hello"])
    err = capsys.readouterr().err
    assert out.shape == (1, 384), "the caller must still get a correct vector"
    assert auto.chosen == "cpu", auto.chosen
    assert "npu failed" in err and "device refused" in err, (
        f"the fallback was SILENT ({err!r}): _choice flipped but the operator "
        "sees nothing -- BLE001's leaf claims record-don't-silence"
    )


# ─── engine/server.py:267 -- deep health probe failure ──────────────────────

def test_deep_health_reports_degraded_with_the_reason(capsys):
    """/health?deep=1: the probe's failure IS the answer, so the reason must be
    IN the 503 body -- a caller deciding whether to restart the service reads
    THAT string. Dropping `"error": str(e)` still returns 503 (status survives)
    and stayed green (measured, #146): the body is the contract."""
    # the deep probe's failure comes from pool.get: that is what :267 covers
    conn = _serve(_PoolStub(get_boom=True))
    try:
        status, body = _request(conn, "GET", "/health?deep=1")
    finally:
        conn._srv.shutdown()
    assert status == 503, (status, body)
    assert body.get("status") == "degraded", body
    assert "pool-get exploded" in body.get("error", ""), (
        f"the 503 carries no reason ({body}): 'why is it degraded' is the "
        "operator's question and the handler's answer"
    )


# ─── engine/server.py:340 / :350 -- POST failure paths ─────────────────────

def test_embeddings_post_names_the_load_failure_in_the_503(capsys):
    """pool.get failing (missing HF weights, bad adapter, device refusal) must
    produce a 503 whose message names BOTH the alias/backend AND the error."""
    conn = _serve(_PoolStub(get_boom=True))
    try:
        status, body = _request(conn, "POST", "/v1/embeddings",
                                {"model": "minilm", "input": "hello"})
    finally:
        conn._srv.shutdown()
    assert status == 503, (status, body)
    msg = body["error"]["message"]
    assert "minilm/cpu" in msg, msg
    assert "pool-get exploded" in msg, (
        f"503 without the reason ({msg!r}): the caller cannot tell 'bad model "
        "name' from 'the stack is broken', and both are 503s"
    )


def test_embeddings_post_names_the_inference_failure_in_the_500(capsys):
    """The same SHAPE one layer deeper: load succeeded, forward exploded. The
    500 body must carry the reason; status code alone cannot separate a poison
    input from a dead driver."""
    conn = _serve(_PoolStub(submit_boom=True))
    try:
        status, body = _request(conn, "POST", "/v1/embeddings",
                                {"model": "minilm", "input": "hello"})
    finally:
        conn._srv.shutdown()
    assert status == 500, (status, body)
    msg = body["error"]["message"]
    assert "inference failed" in msg, msg
    assert "submit exploded" in msg, (
        f"500 without the reason ({msg!r}): the reason IS the diagnosis "
        "for the one class of failure this handler covers"
    )


# ─── the BLE001 leaf set itself ─────────────────────────────────────────────

def test_every_blind_handler_carries_a_reason_and_the_count_cannot_widen():
    """The noqas are the ENFORCEMENT home for #146's judgement, so the set
    has a pin: ruff's own RUF100 (selected since #135) kills a leaf that stops
    being needed, and THIS test kills one that was DROPPED -- deleting a
    `# noqa: BLE001` from a handler turns the selected BLE001 rule red AT
    lint time, but a site that moves into a file outside ruff's reach would
    vanish silently. The count+CODE pin makes the production set explicit:
    nine findings, one leaf each, and every leaf REASONED (`-- <text>`)
    exactly like #128's PTH leaves, because a bare noqa is the false-record
    class #128 already killed.

    The scan reads the SAME two production trees ruff checks (engine/,
    xdna_npu/), and each leaf line must still sit on/above a blind handler --
    a leaf orphaned from its handler is a stale excuse."""
    leaves: list[tuple[str, int]] = []
    unreasoned: list[str] = []
    # the SAME four trees CI's ruff steps check: a leaf anywhere ruff sees is
    # part of this pin, and a leaf in a file ruff does NOT see is a silent
    # hole (serve/ and iron/ are `--select F` only, so BLE001 cannot reach
    # them at all -- ADR-0001 freeze, recorded not hidden).
    for pkg in ("engine", "xdna_npu", "tests", "scripts"):
        for f in sorted((REPO / pkg).rglob("*.py")):
            # A guard cannot be its own evidence (#135's lesson): THIS file's
            # docstring and prose CITE the `noqa: BLE001` token it scans for,
            # so scanning it would count prose as leaves and report absolute
            # paths. Excluded BY identity, not by name pattern.
            if f.resolve() == Path(__file__).resolve():
                continue
            for lineno, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                if "noqa: BLE001" in line:
                    leaves.append((f.relative_to(REPO).as_posix(), lineno))
                    tail = line.split("BLE001", 1)[1]
                    if "--" not in tail or not tail.split("--", 1)[1].strip():
                        unreasoned.append(
                            f.relative_to(REPO).as_posix() + f":{lineno}")
    assert not unreasoned, (
        f"{len(unreasoned)} BLE001 leaf(s) WITHOUT a reason: {unreasoned} -- "
        "an unreasoned noqa is the false-record class #128 killed for PTH: "
        "the leaf must name WHY the catch is broad here"
    )
    assert len(leaves) == 9, (
        f"BLE001 leaves measured {len(leaves)} != 9: {sorted(leaves)}. The "
        "surface (8 production handlers + test_errors.py's resolver helper) "
        "has ONE home: this pin plus ruff's selected BLE001. The "
        "surface grew: each new blind handler needs ITS OWN leaf AND its own "
        "contract test in this file (a leaf without a test is the unbacked "
        "assertion #146 exists to prevent); or a handler was narrowed -- "
        "then remove its leaf in the SAME commit and say so here."
    )
    # every leaf must still belong to a blind handler within its own line's
    # statement region (the noqa sits ON the `except` line ruff flags)
    for path, lineno in leaves:
        src = (REPO / path).read_text(encoding="utf-8").splitlines()
        assert "except" in src[lineno - 1], (
            f"{path}:{lineno} carries a BLE001 leaf on a line that is not an "
            "`except` -- the handler moved or the leaf is orphaned"
        )
