"""Marker-protocol tests (#95): writer/reader linkage and the loud failure.

The generated scripts report results by printing single-line markers on the
subprocess streams; the parent parses them back out. The vocabulary is defined
exactly once, in ``xdna_npu/embed.py`` (the protocol's one home). Before #95
the writer and reader halves were spelled independently, so renaming the
writer left every test green while ``run_on_npu`` returned an empty embedding
with ``error=""`` -- a silently wrong result. These tests pin the linkage.

Method: the round trips below EXECUTE the writer's own print lines (extracted
from the built script text, exactly as the subprocess would run them) and feed
the bytes they produce to the parent-side parser. Writer and reader are thus
exercised together -- the parser input is never a restatement of the writer.
"""

import io
import json
import subprocess
from contextlib import redirect_stdout

from xdna_npu import embed, runner


def _proc(stdout: str, returncode: int | None = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=["x"], returncode=returncode,
                                       stdout=stdout, stderr="")


def _emit_lines(script: str, values: dict) -> str:
    """Execute the marker-emitting print lines of a generated script and
    return exactly what the subprocess would have printed on stdout.

    The scripts mark failures with ``raise SystemExit(2)`` after the error
    line; that exit is the subprocess's, not this harness's, so it is caught.
    """
    markers = set(embed.EMBED_RUN_PARSED) | set(embed.EP_PROBE_PARSED)
    out = io.StringIO()
    glb = {"json": json, **values}
    with redirect_stdout(out):
        for line in script.splitlines():
            if any(m in line for m in markers):
                try:
                    exec(line.strip(), glb)
                except SystemExit:
                    pass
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
    """__TOKERR__ (tokenizer script) and __ERR__ (NPU session + EP probe)
    carry the script's own diagnosis into the parsed result."""
    printed = _emit_lines(
        runner._tokenizer_run_script(runner.EmbedConfig(model_name="m")),
        {"e": OSError("tokenizer.json missing")})
    assert printed == "__TOKERR__ tokenizer.json missing\n", printed
    res = runner._parse_embed_run(_proc(printed), "t", device="CPU")
    assert res.error == "tokenizer error: tokenizer.json missing", res.error

    printed = _emit_lines(
        runner._npu_session_script("/m.onnx", "/v.json", "/cache", "/site"),
        {"e": RuntimeError("boom")})
    assert printed == "__ERR__ custom_op: boom\n", printed
    res = runner._parse_embed_run(_proc(printed), "t", device="NPU")
    assert res.error == "custom_op: boom", res.error


def test_ep_probe_writer_reader_round_trip(monkeypatch, tmp_path):
    """probe_ep parses the bytes its own probe fragment emits (stubbed
    subprocess, no device)."""
    (tmp_path / "voe").mkdir()
    monkeypatch.setattr(embed, "site_packages_of", lambda py: str(tmp_path))

    printed = _emit_lines(embed._EP_PROBE_FRAGMENT, {
        "avps": ["VitisAIExecutionProvider", "CPUExecutionProvider"],
        "s": type("S", (), {"get_providers": lambda self: ["VitisAIExecutionProvider"]})(),
        "e": RuntimeError("unused"),
    })
    assert printed.startswith("__AVPS__ "), printed

    monkeypatch.setattr(embed.subprocess, "run", lambda *a, **k: _proc(printed))
    p = embed.probe_ep(python="python3.12")
    assert p.vitisai_available and p.session_initialized
    assert p.providers == ["VitisAIExecutionProvider"]


# ── linkage: the test that catches the measured #95 mutation ────────────────

def test_linkage_every_parsed_marker_is_emitted_by_its_writers():
    """Every marker a parent-side parser recognises must appear in the writer
    fragments of its channel, as built from the constants. Renaming or
    deleting one half of the protocol fails here AND in the round trips --
    before #95 this mutation left the whole suite green."""
    run_channel_writers = "\n".join([
        runner._cpu_embed_script("/tmp/fake/model.onnx", None),
        runner._tokenizer_run_script(runner.EmbedConfig(model_name="m")),
        runner._npu_session_script("/m.onnx", "/v.json", "/cache", "/site"),
    ])
    for marker in embed.EMBED_RUN_PARSED:
        assert marker in run_channel_writers, \
            f"reader recognises {marker} but no run-channel writer emits it"

    for marker in embed.EP_PROBE_PARSED:
        assert marker in embed._EP_PROBE_FRAGMENT, \
            f"probe reader recognises {marker} but the probe writer does not emit it"


# ── loud failure: the defect the unlinked literals enabled ──────────────────

def test_missing_marker_is_loud_not_silently_empty():
    """Exit 0 with NO marker at all: writer and reader have drifted (or the
    script died before printing). Must surface as an error -- before #95 this
    returned an empty embedding with error="", masquerading as success."""
    res = runner._parse_embed_run(_proc("warmup done\nall good\n"), "t", device="NPU")
    assert res.embedding is None and res.dim == 0
    assert res.error, "protocol produced nothing yet was reported as success"
    assert embed.MARKER_EMBEDDING in res.error, res.error


def test_marker_seen_but_malformed_stays_quiet():
    """The pre-existing lenient contract (owned by test_runner_enable.py) is
    preserved: a marker line that APPEARS but carries an unparseable payload
    degrades to dim 0 without synthesising an error. Only a marker that never
    appears is loud."""
    res = runner._parse_embed_run(_proc("__EMB__ not-json"), "t", device="CPU")
    assert res.error == "" and res.dim == 0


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
