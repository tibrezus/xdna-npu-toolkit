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
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from xdna_npu.timeouts import MODEL_RUN_TIMEOUT

SAMPLE = "dogs and cats play together in the sunny park on a warm afternoon"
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

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "BenchRow":
        return cls(tag=d["tag"], batch=d.get("batch"),
                   ms_per_text=d.get("ms_per_text"),
                   ms_per_batch=d.get("ms_per_batch"), dim=d.get("dim"),
                   unavailable=d.get("unavailable", ""))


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


def measure(make_backend, b, spec, sizes, compiled: bool = False) -> list[BenchRow]:
    """Run `sizes` batches through backend `b` and return BenchRows.

    `make_backend` is the caller's factory (engine/cli.py passes its own
    `make_backend`, so a test stub on that name remains the seam)."""
    try:
        eng = make_backend(b, spec, use_compile=compiled)
        eng.warmup()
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
        chosen = getattr(eng, "chosen", None) or getattr(eng, "name", b)
        tag = f"{b}->{chosen}" if b == "auto" and chosen else b
        if compiled:
            # tag the mode: a compiled row is not comparable with an eager row
            # and a benchmark that mixes them silently is worse than no data.
            tag += "+compiled"
        rows.append(BenchRow(tag=tag, batch=n, ms_per_text=dt * 1000 / n,
                             ms_per_batch=dt * 1000, dim=eng.dim))
    return rows


def run_subprocess(model: str, backend: str, sizes_csv: str,
                   compiled: bool = False) -> list[BenchRow]:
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
