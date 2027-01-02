"""Device-free tests for the engine command layer (`xdna-embed`) (#119).

`engine/cli.py` is the shipped `xdna-embed` surface -- embed/server/bench/list/info
-- and sat at 52 % coverage on this tree (109 of 229 statements unexecuted;
-- the issue read 45 % against the older tree it was filed on) with only an
-- `--help` smoke: every `cmd_*` handler
was unpinned, which is exactly how #98 shipped a crashed `cmd_list`/`cmd_info`
unnoticed. Same defect class #104 closed for `xdna_npu/cli.py`.

The workers behind the handlers are stubbed at the cli module boundary (the
names cli.py imported from `engine.backends`: make_backend, gpu_available,
npu_available, npu_device_node, gpu_name; `subprocess.run` for the bench
child; `engine.server.serve` for the server command), so no test touches a
device, XRT, torch compile, weights, or the network. Assertions pin what is
printed (operator-visible shape) and what the shell sees (exit codes /
argparse codes), plus the plumbing a handler must pass through.

The `python -m` entry points (`engine/__main__.py`, `xdna_npu/__main__.py`,
`engine/cli.py`'s `__main__` guard -- the bench child re-execs exactly that)
are executed in-process via runpy so the smoke covers their statements without
needing installed console scripts. Decision recorded on #119: the files are
kept, not deleted -- they are the entry points for `python -m engine` /
`python -m xdna_npu` / the bench re-exec.
"""

import io
import json
import runpy
import subprocess
import sys

import numpy as np
import pytest

from engine import bench, cli, server as server_mod


# --- helpers -------------------------------------------------------------------

def run_main(capsys, argv):
    """Drive engine.cli.main through the real parser.

    engine's cmd_* handlers return None on success -- the shell sees 0 -- so
    that is normalised here; argparse's SystemExit (help 0, usage error 2) and
    the handlers' own sys.exit (1/2) are mapped onto their code.
    """
    try:
        rc = cli.main(argv)
    except SystemExit as e:
        rc = e.code
    cap = capsys.readouterr()
    return (0 if rc is None else rc), cap.out, cap.err


class StubBackend:
    """Fake engine backend: records embed() calls, returns fixed-shape vectors."""

    name = "stub"

    def __init__(self, spec, calls=None, last_choice=None):
        self.spec = spec
        self.calls = calls if calls is not None else []
        self.chosen = last_choice

    def warmup(self):
        pass

    def embed(self, texts):
        self.calls.append(list(texts))
        return np.zeros((len(texts), self.spec.dim or 4), np.float32)

    @property
    def dim(self):
        return self.spec.dim or 4


class StubAuto(StubBackend):
    """Duck-typed stand-in for AutoBackend (cmd_embed special-cases it by
    isinstance, so the tests monkeypatch cli.AutoBackend to this class)."""

    name = "auto"


def backend_recorder(ret=None, cls=StubBackend):
    """Stub for cli.make_backend: records (backend, spec, kwargs), returns ret."""
    calls = []

    def factory(backend, spec, **kw):
        calls.append((backend, spec, kw))
        return ret if ret is not None else cls(spec)

    return factory, calls


def fake_stdin(text, tty):
    """A stdin stand-in with a controllable isatty (TTY vs piped form)."""
    s = io.StringIO(text)
    s.isatty = lambda: tty
    return s


# --- parser surface -------------------------------------------------------------

SUBCOMMANDS = ["embed", "server", "bench", "compile", "list", "info", "models", "prepare", "doctor", "selftest"]


def test_help_lists_every_subcommand(capsys):
    rc, out, _ = run_main(capsys, ["--help"])
    assert rc == 0
    for name in SUBCOMMANDS:
        assert name in out


@pytest.mark.parametrize("name", SUBCOMMANDS)
def test_subcommand_help_renders_usage(capsys, name):
    rc, out, _ = run_main(capsys, [name, "--help"])
    assert rc == 0
    assert f"usage: xdna-embed {name}" in out


def test_no_args_is_a_defined_usage_error(capsys):
    rc, _, err = run_main(capsys, [])
    assert rc == 2
    assert "required" in err


def test_unknown_subcommand_is_a_usage_error(capsys):
    rc, _, err = run_main(capsys, ["frobnicate"])
    assert rc == 2
    assert "invalid choice" in err


def test_version_flag(capsys):
    from engine import __version__
    rc, out, _ = run_main(capsys, ["--version"])
    assert rc == 0
    assert out.strip() == f"xdna-embed {__version__}"


# --- embed: input sources (TTY and non-TTY form) --------------------------------

def _embed_argv(*extra):
    return ["embed", "-b", "cpu", *extra]


def test_embed_positional_texts_reach_the_backend_and_stdout(capsys, monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "make_backend",
                        lambda b, spec, **kw: StubBackend(spec, calls=calls))
    rc, out, err = run_main(capsys, _embed_argv("dogs play", "in the park"))
    assert rc == 0
    assert calls == [["dogs play", "in the park"]]  # both texts, in order
    assert "input    : 2 text(s)" in err
    assert "dim      : 384" in err
    assert "load     :" in err and "eval     :" in err
    # compact format: one space-separated vector per text, on stdout
    assert len(out.strip().splitlines()) == 2
    assert all(ln == " ".join(["0.000000"] * 384) for ln in out.strip().splitlines())


def test_embed_reads_texts_from_an_input_file(capsys, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(cli, "make_backend",
                        lambda b, spec, **kw: StubBackend(spec, calls=calls))
    f = tmp_path / "corpus.txt"
    f.write_text("first text\n\nsecond text\n")  # the blank line must be skipped
    rc, _, err = run_main(capsys, _embed_argv("-i", str(f)))
    assert rc == 0
    assert calls == [["first text", "second text"]], "blank lines must be dropped"
    assert "input    : 2 text(s)" in err


def test_embed_dash_input_reads_stdin(capsys, monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "make_backend",
                        lambda b, spec, **kw: StubBackend(spec, calls=calls))
    monkeypatch.setattr(sys, "stdin", fake_stdin("from stdin\n", tty=True))
    rc, _, err = run_main(capsys, _embed_argv("-i", "-"))
    assert rc == 0
    assert calls == [["from stdin"]], "- must read stdin, not open a file named -"


def test_embed_piped_stdin_is_read_without_texts(capsys, monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "make_backend",
                        lambda b, spec, **kw: StubBackend(spec, calls=calls))
    monkeypatch.setattr(sys, "stdin", fake_stdin("piped line\n", tty=False))
    rc, _, err = run_main(capsys, _embed_argv())
    assert rc == 0
    assert calls == [["piped line"]], "piped stdin is the third input source"


def test_embed_tty_with_no_input_is_a_usage_error(capsys, monkeypatch):
    """TTY + no texts + no --input must fail loudly (exit 2) instead of blocking
    on a read that would hang an interactive user forever."""
    monkeypatch.setattr(sys, "stdin", fake_stdin("", tty=True))
    rc, _, err = run_main(capsys, _embed_argv())
    assert rc == 2
    assert "error: no input" in err


# --- embed: backend selection ---------------------------------------------------

def test_embed_gpu_without_accelerator_falls_back_to_cpu_with_a_warning(
        capsys, monkeypatch):
    """The fallback must pin use_compile=False: a -b gpu request that silently
    lands on cpu must not carry a compile request meant for the accelerator."""
    monkeypatch.setattr(cli, "gpu_available", lambda: False)
    factory, calls = backend_recorder()
    monkeypatch.setattr(cli, "make_backend", factory)
    rc, _, err = run_main(capsys, ["embed", "hi", "-b", "gpu"])
    assert rc == 0
    assert "warn: -b gpu requested" in err
    assert calls[0][0] == "cpu" and calls[0][2] == {"use_compile": False}, calls


def test_embed_npu_request_for_an_uncompiled_model_falls_back_to_cpu(
        capsys, monkeypatch):
    """The NPU is not a universal JIT: a model without compiled kernels must
    warn and fall back to cpu, not hand 'npu' to the factory."""
    factory, calls = backend_recorder()
    monkeypatch.setattr(cli, "make_backend", factory)
    rc, _, err = run_main(capsys, ["embed", "hi", "-b", "npu", "-m", "some/org-x"])
    assert rc == 0
    assert "has no compiled NPU kernels" in err
    assert calls[0][0] == "cpu" and calls[0][2] == {"use_compile": False}, calls


def test_embed_backend_failure_exits_one_with_the_reason(capsys, monkeypatch):
    # A DEVICE diagnosis (taxonomy) is what `_backend_for` formats as one line
    # and exits 1 on. The pre-#101 test raised a plain RuntimeError and passed
    # only because the handler was a catch-all; #101 narrowed it, so this now
    # has to name the category that actually reaches that path.
    from xdna_npu.errors import DeviceOperationError
    def factory(backend, spec, **kw):
        raise DeviceOperationError("xrt-smi configure did not answer within 30s")
    monkeypatch.setattr(cli, "make_backend", factory)
    rc, _, err = run_main(capsys, ["embed", "hi", "-b", "npu", "-m", "minilm"])
    assert rc == 1
    assert "error: xrt-smi configure did not answer within 30s" in err


def test_embed_backend_registry_bug_propagates_as_a_traceback(capsys, monkeypatch):
    """The other direction of #101's narrowing, pinned so the narrowing is
    distinguishable from the catch-all it replaced: an unknown adapter is a
    registry/design bug, so it must NOT be formatted as a device diagnosis."""
    def factory(backend, spec, **kw):
        raise RuntimeError("NPU adapter 'nope' not implemented")
    monkeypatch.setattr(cli, "make_backend", factory)
    with pytest.raises(RuntimeError, match="not implemented"):
        run_main(capsys, ["embed", "hi", "-b", "npu", "-m", "minilm"])


def test_embed_auto_reports_the_calibrated_choice(capsys, monkeypatch):
    """`auto` must say WHICH backend it picked -- a benchmark that only says
    'auto' hides the machine-dependent decision the whole mode exists for."""
    monkeypatch.setattr(cli, "AutoBackend", StubAuto)
    monkeypatch.setattr(cli, "make_backend",
                        lambda b, spec, **kw: StubAuto(spec, last_choice="npu"))
    rc, _, err = run_main(capsys, ["embed", "hi", "-b", "auto", "-m", "minilm"])
    assert rc == 0
    assert "auto->npu" in err


# --- embed: output formats ------------------------------------------------------

def _stub_backend(calls=None):
    def factory(b, spec, **kw):
        return StubBackend(spec, calls=calls)
    return factory


def test_embed_compact_format_prints_one_vector_per_text(capsys, monkeypatch):
    monkeypatch.setattr(cli, "make_backend", _stub_backend())
    rc, out, _ = run_main(capsys, ["embed", "hi", "again", "-b", "cpu"])
    assert rc == 0  # compact is the default format
    lines = out.strip().splitlines()
    assert len(lines) == 2 and all(ln == " ".join(["0.000000"] * 384) for ln in lines)


def test_embed_json_format_is_one_machine_readable_line(capsys, monkeypatch):
    monkeypatch.setattr(cli, "make_backend", _stub_backend())
    rc, out, _ = run_main(capsys, ["embed", "hi", "-b", "cpu", "-f", "json"])
    assert rc == 0
    assert out.count("\n") == 1, out  # compact JSON: exactly one line
    doc = json.loads(out)
    assert doc == [{"text": "hi", "embedding": [0.0] * 384}]


def test_embed_pretty_json_is_indented(capsys, monkeypatch):
    monkeypatch.setattr(cli, "make_backend", _stub_backend())
    rc, out, _ = run_main(capsys, ["embed", "hi", "-b", "cpu", "-f", "json", "--pretty"])
    assert rc == 0
    assert out.count("\n") > 3, out  # indented: many lines for one text
    assert json.loads(out) == [{"text": "hi", "embedding": [0.0] * 384}]


def test_embed_numpy_format_writes_the_file(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "make_backend", _stub_backend())
    out_path = tmp_path / "vecs"
    rc, _, err = run_main(capsys,
                          ["embed", "hi", "-b", "cpu", "-f", "numpy", "-o", str(out_path)])
    assert rc == 0
    assert f"wrote {out_path}" in err
    saved = np.load(str(out_path) + ".npy")
    assert saved.shape == (1, 384)


def test_embed_numpy_without_output_is_a_hint_not_a_crash(capsys, monkeypatch):
    monkeypatch.setattr(cli, "make_backend", _stub_backend())
    rc, out, err = run_main(capsys, ["embed", "hi", "-b", "cpu", "-f", "numpy"])
    assert rc == 0
    assert "use --output FILE" in err
    assert out == "", "numpy format without a target must not print vectors"


# --- server ---------------------------------------------------------------------

def test_server_passes_every_flag_through(capsys, monkeypatch):
    calls = []
    monkeypatch.setattr(server_mod, "serve",
                        lambda *a, **k: calls.append((a, k)))
    rc, _, _ = run_main(capsys, [
        "server", "-m", "minilm", "-b", "cpu", "--host", "0.0.0.0",
        "--port", "9000", "--max-batch", "16", "--batch-window-ms", "2.5",
        "--max-input-items", "10", "--max-text-chars", "100", "--no-compile"])
    assert rc == 0
    assert len(calls) == 1, calls
    args, kw = calls[0]
    assert args == ("0.0.0.0", 9000, "minilm", "cpu")
    assert kw == {"max_batch": 16, "window_ms": 2.5, "max_items": 10,
                  "max_chars": 100, "use_compile": False,
                  "extra_models": [], "log_level": "info",
                  "log_format": "text"}, kw


def test_server_warns_when_the_model_has_no_npu_kernels(capsys, monkeypatch):
    calls = []
    monkeypatch.setattr(server_mod, "serve", lambda *a, **k: calls.append(k))
    rc, _, err = run_main(capsys, ["server", "-b", "npu", "-m", "some/org-x"])
    assert rc == 0
    assert "has no NPU kernels" in err, err
    assert len(calls) == 1, "the warning must not stop the server"


# --- bench: subprocess worker ---------------------------------------------------

def _completed(stdout="", stderr="", rc=0):
    return subprocess.CompletedProcess([], rc, stdout=stdout, stderr=stderr)


def _row(tag, batch=2, dim=384):
    return bench.BenchRow(tag=tag, batch=batch, ms_per_text=1.0,
                          ms_per_batch=1.0 * batch, dim=dim)


def test_bench_subprocess_reads_json_rows_not_the_printed_table(monkeypatch):
    """#168: the child emits JSON rows; the parent reconstructs BenchRows.
    NEGATIVE CONTROL: feed the old printed TABLE and the parse is a loud
    protocol error (a row saying so), not a silent line-prefix filter."""
    rows = [_row("cpu", 1), _row("cpu", 8)]
    out = _completed(stdout=bench.rows_to_json(rows) + "\n")
    monkeypatch.setattr(bench.subprocess, "run", lambda *a, **k: out)
    assert bench.run_subprocess("minilm", "cpu", "1,8") == rows

    table = _completed(stdout="backend  batch  ms/text  ms/batch  dim\n"
                              "cpu          1    0.500     0.500  384\n")
    monkeypatch.setattr(bench.subprocess, "run", lambda *a, **k: table)
    got = bench.run_subprocess("minilm", "cpu", "1,8")
    assert len(got) == 1 and got[0].unavailable.startswith("unreadable child output")


def test_bench_worker_propagates_the_compile_mode(monkeypatch):
    monkeypatch.delenv("XDNA_TORCH_COMPILE", raising=False)
    seen = []

    def fake_run(cmd, env=None, **kw):
        seen.append((cmd, env))
        return _completed(stdout="")

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    bench.run_subprocess("minilm", "cpu", "1", compiled=True)
    cmd, env = seen[0]
    assert "--compile" in cmd, cmd
    assert "--internal" in cmd, cmd      # without it the child fans out again
    # forever: this is not style, the parent's whole subprocess-isolation design
    # depends on the child knowing it must run in-process (gate M21 survived).
    assert env["XDNA_TORCH_COMPILE"] == "1", env
    bench.run_subprocess("minilm", "cpu", "1", compiled=False)
    cmd, env = seen[1]
    assert "--compile" not in cmd
    assert "XDNA_TORCH_COMPILE" not in env, "eager mode must not leak the env gate"


def test_bench_worker_failure_becomes_an_unavailable_row(monkeypatch):
    out = _completed(rc=3, stderr="Traceback ...\nRuntimeError: npu on fire\n")
    monkeypatch.setattr(bench.subprocess, "run", lambda *a, **k: out)
    rows = bench.run_subprocess("minilm", "npu", "1")
    assert len(rows) == 1 and rows[0].tag == "npu"
    line = bench.render_row(rows[0])
    assert "unavailable" in line and "RuntimeError: npu on fire" in line


def test_the_row_renderer_is_the_one_table_format():
    """#168: ONE renderer prints both a measured row and an unavailable row;
    the old code wrote the layout three times with two column widths (14 vs 10)."""
    line = bench.render_row(_row("cpu", 8))
    assert line == "cpu                 8     1.000       8.0   384"
    miss = bench.render_row(bench.unavailable("npu", "no device"))
    assert miss == "npu                 -         -         -  (unavailable: no device)"
    assert bench.HEADER.startswith("backend"), bench.HEADER


# --- bench: the command ---------------------------------------------------------

def test_bench_single_backend_runs_in_process(capsys, monkeypatch):
    monkeypatch.delenv("XDNA_TORCH_COMPILE", raising=False)
    factory, calls = backend_recorder()
    monkeypatch.setattr(cli, "make_backend", factory)
    worker, wcalls = backend_recorder([_row("cpu")])
    monkeypatch.setattr(cli.bench, "run_subprocess", worker)
    rc, out, _ = run_main(capsys, ["bench", "-m", "minilm", "-b", "cpu",
                                   "--sizes", "2,4"])
    assert rc == 0
    assert len(calls) == 1 and calls[0][0] == "cpu", calls
    assert calls[0][2] == {"use_compile": False}, calls
    assert wcalls == [], "a single backend must run in-process, not re-exec"
    assert "backend" in out and out.count("cpu") >= 2, out  # one row per size


def test_bench_all_fans_out_one_subprocess_per_backend(capsys, monkeypatch):
    monkeypatch.setattr(cli, "gpu_available", lambda: True)
    monkeypatch.delenv("XDNA_TORCH_COMPILE", raising=False)
    calls = []

    def fake_worker(model, backend, sizes_csv, compiled=False, verify=False):
        calls.append((model, backend, sizes_csv, compiled))
        return [_row(f"row-{backend}")]

    monkeypatch.setattr(cli.bench, "run_subprocess", fake_worker)
    rc, out, _ = run_main(capsys, ["bench", "-m", "minilm", "-b", "all",
                                   "--sizes", "2,4"])
    assert rc == 0
    # minilm has compiled kernels, gpu faked present -> the full sweep
    assert [c[1] for c in calls] == ["cpu", "gpu", "npu", "auto"], calls
    assert all(c[0] == "minilm" and c[2] == "2,4" and c[3] is False for c in calls)
    for b in ("cpu", "gpu", "npu", "auto"):
        assert f"row-{b}" in out


def test_bench_all_skips_backends_the_machine_cannot_run(capsys, monkeypatch):
    """No accelerator + uncompiled model -> only cpu and auto are measured."""
    monkeypatch.setattr(cli, "gpu_available", lambda: False)
    calls = []
    monkeypatch.setattr(cli.bench, "run_subprocess",
                        lambda m, b, s, compiled=False, verify=False: calls.append(b) or [_row(f"row-{b}")])
    rc, out, _ = run_main(capsys, ["bench", "-m", "some/org-x", "-b", "all"])
    assert rc == 0
    assert calls == ["cpu", "auto"], calls
    assert "row-npu" not in out and "row-gpu" not in out


def test_bench_internal_flag_is_the_parent_worker_mode(capsys, monkeypatch):
    """--internal (hidden) is how the parent bench re-exec drives ONE (model,
    backend) combo in-process: it must stay a single-backend, in-process run
    -- a worker that fanned back out into subprocesses would recurse forever.
    It emits JSON ROWS (#168), never the table.
    """
    monkeypatch.delenv("XDNA_TORCH_COMPILE", raising=False)
    factory, calls = backend_recorder()
    monkeypatch.setattr(cli, "make_backend", factory)
    worker, wcalls = backend_recorder([_row("all")])
    monkeypatch.setattr(cli.bench, "run_subprocess", worker)
    # `-b all` is the ONLY argument set that distinguishes the `if args.internal`
    # branch from the plain single-backend branch; with `-b cpu` the two paths
    # are identical, so the old invocation could not tell the guard removed
    # from the guard present (gate mutation M13 survived it).
    rc, out, _ = run_main(capsys, ["bench", "-m", "minilm", "-b", "all",
                                   "--sizes", "2", "--internal"])
    assert rc == 0
    assert len(calls) == 1 and calls[0][0] == "all", calls
    assert wcalls == [], "an internal worker must never re-fan-out into subprocesses"
    # the child protocol is JSON rows, not the printed table
    rows = bench.rows_from_json(out)
    assert [r.tag for r in rows] == ["all"], rows
    assert "backend" not in out, "the internal worker must not print the table header"


def test_bench_compiled_rows_are_tagged(capsys, monkeypatch):
    """A compiled benchmark row is not comparable with an eager row; the tag is
    the only defence against silently mixing modes in a comparison."""
    monkeypatch.setattr(cli, "make_backend",
                        lambda b, spec, **kw: StubBackend(spec))
    rc, out, _ = run_main(capsys, ["bench", "-m", "minilm", "-b", "cpu",
                                   "--sizes", "2", "--compile"])
    assert rc == 0
    assert "+compiled" in out, out


def test_bench_auto_row_carries_the_calibrated_choice(capsys, monkeypatch):
    monkeypatch.setattr(cli, "make_backend",
                        lambda b, spec, **kw: StubBackend(spec, last_choice="cpu"))
    rc, out, _ = run_main(capsys, ["bench", "-m", "minilm", "-b", "auto",
                                   "--sizes", "2"])
    assert rc == 0
    assert "auto->cpu" in out, out


def test_bench_unavailable_backend_costs_a_row_not_a_crash(capsys, monkeypatch):
    def factory(b, spec, **kw):
        raise RuntimeError("no accessible NPU device node")
    monkeypatch.setattr(cli, "make_backend", factory)
    rc, out, _ = run_main(capsys, ["bench", "-m", "minilm", "-b", "npu",
                                   "--sizes", "2"])
    assert rc == 0
    assert "(unavailable: no accessible NPU device nod" in out, out


# --- list -----------------------------------------------------------------------

def test_list_prints_the_registry_with_a_device(capsys, monkeypatch):
    monkeypatch.setattr(cli, "npu_available", lambda: True)
    rc, out, _ = run_main(capsys, ["list"])
    assert rc == 0
    assert "minilm" in out and "sentence-transformers/all-MiniLM-L6-v2" in out
    assert "(no device)" not in out


def test_list_flags_compiled_models_without_a_device(capsys, monkeypatch):
    monkeypatch.setattr(cli, "npu_available", lambda: False)
    rc, out, _ = run_main(capsys, ["list"])
    assert rc == 0
    assert "(no device)" in out, "a compiled model with no NPU must be marked"
    assert "CPU-only" in out  # the guidance line survives


def _write_compiled_family(root, alias="org/bert-base"):
    from engine.compile import geometry_from_config, write_manifest
    geom = geometry_from_config({
        "model_type": "bert", "hidden_size": 768, "intermediate_size": 3072,
        "num_attention_heads": 12, "num_hidden_layers": 12, "vocab_size": 30522,
        "max_position_embeddings": 512})
    write_manifest({
        "family": geom.family, "M": 4096, "batch": 64, "max_seq": 64,
        "hidden": geom.hidden, "intermediate": geom.intermediate,
        "shapes": [{"name": s.name, "K": s.K, "N": s.N,
                    "xclbin": f"{s.name}.xclbin", "insts": f"{s.name}.insts.bin",
                    "xclbin_bytes": 10, "insts_bytes": 4, "xclbin_sha256": "0" * 64}
                   for s in geom.shapes],
        "models": [geom.model_entry(alias, alias)],
    }, root / geom.family / "manifest.json")
    return geom


def test_list_shows_a_compiled_family_model(capsys, monkeypatch, tmp_path):
    """#175: a manifest in the gemms root shows up as NPU-ready in `list`."""
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path))
    monkeypatch.setattr(cli, "npu_available", lambda: True)
    _write_compiled_family(tmp_path)
    rc, out, _ = run_main(capsys, ["list"])
    assert rc == 0
    row = [ln for ln in out.splitlines() if "org/bert-base" in ln]
    assert row, out
    assert "768" in row[0] and "bert-768-3072" in row[0]


# --- compile ---------------------------------------------------------------------

def _fake_compile_result():
    from engine.compile import CompileResult
    shape = {"name": "qkvfused", "K": 384, "N": 1152, "xclbin_bytes": 79215}
    return CompileResult(alias="org/model-a", family="bert-384-1536",
                         manifest_path="/tmp/bert-384-1536/manifest.json",
                         shapes=(shape,), reused=False)


def test_compile_prints_the_family_shapes_and_next_step(capsys, monkeypatch):
    from engine import compile as compile_mod
    seen = []
    monkeypatch.setattr(compile_mod, "compile_model",
                        lambda model, **kw: (seen.append((model, kw)),
                                             _fake_compile_result())[1])
    monkeypatch.setattr(cli, "machine_generation", lambda: "XDNA 1")
    rc, out, _ = run_main(capsys, ["compile", "org/model-a", "--alias", "alias-a",
                                   "--pooling", "cls"])
    assert rc == 0
    assert seen == [("org/model-a", {"alias": "alias-a", "pooling": "cls", "max_seq": None,
                                     "target": "aie2"})]
    assert "bert-384-1536" in out and "built kernels" in out
    assert "target aie2" in out
    assert "qkvfused" in out and "79215 B xclbin" in out
    assert "xdna-embed embed -m org/model-a -b npu" in out


def test_compile_error_is_one_line_and_exits_one(capsys, monkeypatch):
    from engine import compile as compile_mod
    from xdna_npu.errors import StackNotReadyError

    def boom(model, **kw):
        raise StackNotReadyError("IRON/AIE compile toolchain incomplete: aiecc")

    monkeypatch.setattr(compile_mod, "compile_model", boom)
    rc, out, err = run_main(capsys, ["compile", "org/model-a"])
    assert rc == 1
    assert "error: IRON/AIE compile toolchain incomplete" in err
    assert out == ""


def test_compile_invalid_config_is_a_value_error_line(capsys, monkeypatch):
    from engine import compile as compile_mod

    def boom(model, **kw):
        raise ValueError("model_type 'gpt2' is not a BERT-class encoder")

    monkeypatch.setattr(compile_mod, "compile_model", boom)
    rc, _, err = run_main(capsys, ["compile", "org/gpt2"])
    assert rc == 1
    assert "error: model_type 'gpt2'" in err


# --- info: memlock report -------------------------------------------------------

def _run_info(capsys, monkeypatch, tmp_path, limit, node=True):
    import resource
    import xdna_npu.ioctl as ioctl
    if node:
        f = tmp_path / "accel0"
        f.write_text("")
        monkeypatch.setattr(ioctl, "find_device_node", lambda: str(f))
    else:
        monkeypatch.setattr(ioctl, "find_device_node", lambda: None)
    monkeypatch.setattr(cli, "gpu_name", lambda: "")
    if limit is None:
        # OSError, not ValueError: the handler catches (ImportError, OSError)
        # -- the reachable failures of getrlimit (the import and the syscall).
        # A ValueError would only come from an invalid resource CONSTANT, so
        # raising it tested an unreachable path and passed on the pre-#101
        # catch-all (`except Exception: pass`).
        def boom(*a):
            raise OSError("rlimit unavailable")
        monkeypatch.setattr(resource, "getrlimit", boom)
    else:
        monkeypatch.setattr(resource, "getrlimit", lambda res: limit)
    return run_main(capsys, ["info"])


def test_info_lists_a_compiled_family_model(capsys, monkeypatch, tmp_path):
    """`info` reports compiled-family manifests, not only the static REGISTRY."""
    import resource
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path))
    _write_compiled_family(tmp_path)
    rc, out, _ = _run_info(capsys, monkeypatch, tmp_path,
                           (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    assert rc == 0
    row = [ln for ln in out.splitlines() if "org/bert-base" in ln]
    assert row, out
    assert "bert-768-3072" in row[0]


def test_info_reports_unlimited_memlock_as_ok(capsys, monkeypatch, tmp_path):
    """#165: info prints the SAME assessment `xdna-npu validate` computes
    (xdna_npu.validate#memlock_check), in validate's PASS/FAIL/WARN vocabulary."""
    import resource
    rc, out, _ = _run_info(capsys, monkeypatch, tmp_path,
                           (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    assert rc == 0
    assert "memlock" in out and "[PASS]" in out and "unlimited" in out


def test_info_reports_a_memlock_shortfall(capsys, monkeypatch, tmp_path):
    rc, out, _ = _run_info(capsys, monkeypatch, tmp_path, (65536, -1))
    assert rc == 0
    # the validate wording (>=256 MiB passes there): a 64 KiB limit FAILs
    assert "[FAIL]" in out and "too low" in out


def test_info_survives_a_failing_memlock_probe(capsys, monkeypatch, tmp_path):
    """A probe that raises (restricted container) must cost the memlock line,
    not the whole report: `info` is a report and states what it could read."""
    rc, out, _ = _run_info(capsys, monkeypatch, tmp_path, limit=None)
    assert rc == 0
    # BOTH halves of the claim: the field is REPORTED AS UNREADABLE (swallowing
    # it silently would leave a reader believing the line had read fine), AND
    # the report continued to the end.
    assert "[WARN]" in out and "could not read" in out, out
    assert "compiled NPU models:" in out, out


# --- `python -m` entry points ---------------------------------------------------

@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # runpy re-executes an imported module
def test_module_entry_points_execute_their_mains(capsys, monkeypatch):
    """engine/__main__.py, xdna_npu/__main__.py and engine/cli.py's __main__
    guard are real invocation paths (`python -m engine`, `python -m xdna_npu`,
    and the bench child's `[python, -m, engine.cli, bench, ...]` re-exec).
    Run each in-process via runpy so the statements are executed AND counted;
    a broken entry point fails here instead of only in a deployed shell.
    The ignored RuntimeWarning is runpy's documented artifact of that
    deliberate re-execution."""
    for module, prog in (("engine", "xdna-embed"),
                         ("xdna_npu", "xdna-npu"),
                         ("engine.cli", "xdna-embed")):
        monkeypatch.setattr(sys, "argv", [prog, "--help"])
        with pytest.raises(SystemExit) as exc:
            runpy.run_module(module, run_name="__main__")
        assert exc.value.code == 0, module
        assert "usage:" in capsys.readouterr().out, module
