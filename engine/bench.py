"""Backend benchmark: a BenchRow value, one renderer, JSON across the seam (#168).

`xdna-embed bench -b all` runs one backend per child process (a warm NPU process
carries compiled-kernel and device state that would contaminate the next combo's
measurement). The parent used to re-parse the child's PRINTED TABLE by line
prefix -- formatting and semantics were one object: a header change or an added
column silently changed what the parent kept, and the "unavailable" row layout
was written three times with two different column widths.

Now the row is a value. The `--internal` child prints JSON rows, the parent
reconstructs `BenchRow`s, and ONE renderer prints the table.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from xdna_npu.timeouts import MODEL_RUN_TIMEOUT

SAMPLE = "dogs and cats play together in the sunny park on a warm afternoon"
VERIFY_TEXTS = ("a dog runs in the park", "the cat sleeps on the sofa",
                "machine learning on the NPU", "Paris is the capital of France")
REPORT_SCHEMA = "xdna-embed-bench/1"
REPORT_NOTES = (
    "timings are from ONE session; never compare ms across sessions (#156)",
    "ms_per_batch is the FASTEST of the samples; the spread fields carry min/median/max",
    "a tag ending in +compiled is a torch.compile (CUDA-graph) row and is not "
    "comparable with an eager row",
    "verify_cos_min is min cos(backend, cpu) on the smoke batch when --verify was given",
)
HEADER = f"{'backend':<14} {'batch':>6} {'ms/text':>9} {'ms/batch':>9} {'dim':>5}"
SEPARATOR = "-" * 47


@dataclass(frozen=True)
class BenchRow:
    """One measured row -- or, when a backend could not run, the ONE unavailable
    row for it (`unavailable` carries the reason; the numbers are None)."""
    tag: str
    batch: int | None = None
    ms_per_text: float | None = None
    ms_per_batch: float | None = None
    dim: int | None = None
    unavailable: str = ""
    # #180: sampling discipline + verification carried in the row itself, so
    # the JSON report and the child protocol cannot lose them.
    samples: int = 0
    min_ms_per_batch: float | None = None
    median_ms_per_batch: float | None = None
    max_ms_per_batch: float | None = None
    compiled: bool = False
    verify_cos_min: float | None = None
    verify_texts: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "BenchRow":
        return cls(tag=d["tag"], batch=d.get("batch"),
                   ms_per_text=d.get("ms_per_text"),
                   ms_per_batch=d.get("ms_per_batch"), dim=d.get("dim"),
                   unavailable=d.get("unavailable", ""),
                   samples=d.get("samples", 0),
                   min_ms_per_batch=d.get("min_ms_per_batch"),
                   median_ms_per_batch=d.get("median_ms_per_batch"),
                   max_ms_per_batch=d.get("max_ms_per_batch"),
                   compiled=d.get("compiled", False),
                   verify_cos_min=d.get("verify_cos_min"),
                   verify_texts=d.get("verify_texts", 0))


def unavailable(tag: str, reason: str) -> BenchRow:
    return BenchRow(tag=tag, unavailable=reason)


def render_row(row: BenchRow) -> str:
    """The ONE table line for a row (data or unavailable)."""
    if row.unavailable:
        return (f"{row.tag:<14} {'-':>6} {'-':>9} {'-':>9}  "
                f"(unavailable: {row.unavailable})")
    return (f"{row.tag:<14} {row.batch:>6} {row.ms_per_text:>9.3f} "
            f"{row.ms_per_batch:>9.1f} {row.dim:>5}")


def render_rows(rows) -> list[str]:
    return [render_row(r) for r in rows]


def rows_to_json(rows) -> str:
    """One JSON object per line: the child -> parent protocol."""
    return "\n".join(json.dumps(r.to_dict()) for r in rows)


def rows_from_json(text: str) -> list[BenchRow]:
    """Parse the child's rows. A non-JSON line is a PROTOCOL ERROR, not a row:
    the old table parser silently dropped anything that did not start with
    'backend' or '---'."""
    rows: list[BenchRow] = []
    for n, ln in enumerate(text.splitlines(), 1):
        ln = ln.strip()
        if not ln:
            continue
        try:
            d = json.loads(ln)
        except json.JSONDecodeError as e:
            raise ValueError(f"bench row {n} is not JSON: {ln[:80]!r}") from e
        if not isinstance(d, dict) or "tag" not in d:
            raise ValueError(f"bench row {n} carries no 'tag': {ln[:80]!r}")
        rows.append(BenchRow.from_dict(d))
    return rows


def cosine(a, b) -> float:
    """Cosine similarity of two vectors as plain Python floats (stdlib only)."""
    va = [float(x) for x in a]
    vb = [float(x) for x in b]
    num = sum(x * y for x, y in zip(va, vb))
    da = math.sqrt(sum(x * x for x in va))
    db = math.sqrt(sum(y * y for y in vb))
    return 0.0 if da == 0.0 or db == 0.0 else num / (da * db)


def verify_cos(make_backend, b: str, spec, eng):
    """(min cos, n_texts) of backend `b` vs the cpu reference on VERIFY_TEXTS.

    Deliberately does NOT catch: `measure` calls it inside its existing blind
    try, so an unloadable backend or CPU reference becomes the unavailable row
    with the reason and the blind-catch inventory stays exactly as documented."""
    va = eng.embed(list(VERIFY_TEXTS))
    if b == "cpu":
        vb = va
    else:
        cpu = make_backend("cpu", spec)
        if hasattr(cpu, "warmup"):
            cpu.warmup()
        vb = cpu.embed(list(VERIFY_TEXTS))
    cos = [cosine(a, c) for a, c in zip(va, vb)]
    return (min(cos) if cos else 0.0), len(VERIFY_TEXTS)


def measure(make_backend, b, spec, sizes, compiled: bool = False,
            verify: bool = False) -> list[BenchRow]:
    """Run `sizes` batches through backend `b` and return BenchRows.

    `make_backend` is the caller's factory (engine/cli.py passes its own
    `make_backend`, so a test stub on that name remains the seam)."""
    try:
        eng = make_backend(b, spec, use_compile=compiled)
        eng.warmup()
        vcos, vtexts = verify_cos(make_backend, b, spec, eng) if verify else (None, 0)
    # blind: benching a backend runs arbitrary model/init code; "unavailable"
    # is the row, the reason goes into the printed row itself
    except Exception as e:  # noqa: BLE001 -- the `# blind:` block above states WHY the catch is broad; tests/test_blind_handlers.py pins that this handler RECORDS the reason rather than silencing it
        return [unavailable(b, f"{str(e)[:30]}")]
    rows: list[BenchRow] = []
    for n in sizes:
        texts = [SAMPLE] * n
        warm = 4 if n <= 8 else 2
        for _ in range(warm):
            eng.embed(texts)
        iters = max(3, 40 // max(n, 1))
        samples = []
        for _ in range(iters):
            t0 = time.time()
            eng.embed(texts)
            samples.append(time.time() - t0)
        dt = min(samples)
        ms = [s * 1000 for s in samples]
        chosen = getattr(eng, "chosen", None) or getattr(eng, "name", b)
        tag = f"{b}->{chosen}" if b == "auto" and chosen else b
        if compiled:
            # tag the mode: a compiled row is not comparable with an eager row
            # and a benchmark that mixes them silently is worse than no data.
            tag += "+compiled"
        rows.append(BenchRow(tag=tag, batch=n, ms_per_text=dt * 1000 / n,
                             ms_per_batch=dt * 1000, dim=eng.dim,
                             samples=len(samples), min_ms_per_batch=min(ms),
                             median_ms_per_batch=statistics.median(ms),
                             max_ms_per_batch=max(ms), compiled=compiled,
                             verify_cos_min=vcos, verify_texts=vtexts))
    return rows


def report(spec, rows, backend: str, sizes, compiled: bool = False,
           verify: bool = False) -> dict:
    """The one machine-readable bench document (#180).

    Schema pinned by tests/test_bench_report.py: `schema`, `model`, `request`,
    `notes` (the honesty conventions travel with the numbers) and `rows`."""
    return {
        "schema": REPORT_SCHEMA,
        "model": {"alias": spec.alias, "hf_id": spec.hf_id,
                  "dim": spec.dim, "pooling": spec.pooling},
        "request": {"backend": backend, "sizes": list(sizes),
                    "compiled": bool(compiled), "verify": bool(verify)},
        "notes": list(REPORT_NOTES),
        "rows": [r.to_dict() for r in rows],
    }


def run_subprocess(model: str, backend: str, sizes_csv: str,
                   compiled: bool = False, verify: bool = False) -> list[BenchRow]:
    """Run one (model, backend) combo in a fresh subprocess for context isolation.

    One NPU backend per process. Not because of a context-count limit (this box
    registers 24 xclbins / 96 hw_contexts at once, measured -- see
    `iron/results/npu-capability-coverage.md`) but because a warm NPU process
    carries compiled-kernel and device state that would contaminate the next
    combo's measurement.
    """
    # subprocess is imported at module scope so the launch is stubbable in
    # tests (same reasoning as ioctl.find_device_node's module-scope glob).
    py = sys.executable
    cmd = [py, "-m", "engine.cli", "bench",
           "-m", model, "-b", backend, "--sizes", sizes_csv, "--internal"]
    # inherit the same env the parent runs with (sys.path etc. set by wrappers)
    env = os.environ.copy()
    if compiled:
        # the mode travels as a flag on the child's argv plus the env var so any
        # nested child agrees by construction.
        cmd.append("--compile")
        env["XDNA_TORCH_COMPILE"] = "1"
    if verify:
        cmd.append("--verify")
    try:
        out = subprocess.run(cmd, env=env, capture_output=True, text=True,  # noqa: S603 -- argv[0]=sys.executable (this interpreter), the rest argparse-built flags (model alias/backend validated upstream, sizes are ints re-joined from [int(s)...]) -- no caller string reaches a NEW binary; #99 timeout bound present
                             # parents[1], neither resolve() nor absolute(): no
                             # symlink resolution, no normpath -- same decision
                             # as the _frozen_seam sys.path entry.
                             cwd=Path(__file__).parents[1],
                             timeout=MODEL_RUN_TIMEOUT)
    except subprocess.TimeoutExpired:
        # a hung backend costs a diagnosable table row, not a hang (#99)
        return [unavailable(backend,
                            f"no answer in {MODEL_RUN_TIMEOUT}s -- hung backend?")]
    try:
        rows = rows_from_json(out.stdout)
    except (ValueError, KeyError, TypeError) as e:
        # the child's rows are a protocol, not prose: say so in the row
        return [unavailable(backend, f"unreadable child output: {e}")]
    if not rows and out.returncode != 0:
        tail = (out.stderr.strip().splitlines() or [""])[-1][:50]
        return [unavailable(backend, f"stderr: {tail}" if tail
                            else f"exit {out.returncode}")]
    return rows
