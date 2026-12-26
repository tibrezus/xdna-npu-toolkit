# ADR-0004: every diagnostic subprocess is bounded; a hang is a diagnosable outcome

- **Status:** accepted
- **Date:** 2026-12
- **Affects:** `xdna_npu/{enable,validate,verdict,embed,runner,cli}.py`, `xdna_npu/timeouts.py`, `engine/bench.py`, `engine/compile.py`. Not `ioctl.py` — it is ctypes/sysfs only and launches nothing.
- **Issue:** #99

## Context

Six subprocess launches had no timeout, so one hung tool turned `xdna-npu
doctor`, `enable`, `embed-setup` or `xdna-embed bench` into a hang with no
named cause. The initial fix (#109) bounded all six, but its first review
found the bounds recorded as folklore: one `PROBE_TIMEOUT` lived in
`ioctl.py` — a ctypes module that spawns nothing — was imported across module
boundaries without documentation, while five sibling probes kept inline
magic numbers (30/5/5/10/10), and two deliberate behaviour changes existed
only in the PR body.

## Decision

1. **Bounds are policy, one home per operation class.**
   `xdna_npu/timeouts.py` holds the cross-module facts:
   `PROBE_TIMEOUT = 15` (read-only inventory probes: `pacman -Q`, `lspci`,
   `rocminfo`, `xrt-smi examine`, `xrt-smi --version`, `ldd -r`,
   `python3.12 --version`, `uv python dir`, `python -c "import site"` —
   the bound is stated against the SLOWEST member, `xrt-smi examine`,
   measured ~1-3 s healthy on the reference machine (same range `enable.py:34`
   records), so 15 s is ~5x, not 15x; the expiry diagnosis names the tool,
   so the bound is one fact, not five),
   `COMPILE_TIMEOUT = 600` (one kernel-build step in `engine/compile.py`),
   `MODEL_RUN_TIMEOUT = 300` (one model run in a worker subprocess; the
   engine's bench worker in `engine/bench.py` re-execs the same workload class
   and imports the same constant instead of duplicating the value). Module-local single-site
   bounds stay at their site (the `transformers` import probe's 10 in
   `xdna_npu/runner.py` -- one consumer, and centralising it would be the
   single-site indirection this file forbids; `INSTALL_TIMEOUT` in
   `xdna_npu/embed.py` next to `AMD_INDEX`; `XRT_SMI_CONFIGURE_TIMEOUT = 30`
   in `enable.py`, a state
   write that is deliberately its own fact). Module map row and the
   cross-package import are recorded in `CONTEXT.md` "Known coupling" item 5.

2. **Two deliberate semantic changes, recorded here because they change what
   the doctor TELLS the user:**

   - **pacman timeout → WARN, never FAIL.** `_pacman_installed` returns
     `None` on `TimeoutExpired`, and "could not conclude" (WARN) is a
     different verdict from "not installed" (FAIL). The old shape would have
     printed the false FAIL "xrt not installed" for a merely locked package
     DB. A timeout with `xrt-smi` also absent from PATH prints a WARN whose
     hint offers only remedies that exist in that branch (no `xrt-smi`
     advice — the tool was just established absent).
   - **A hung rocminfo suppresses the gfx1100 guess.** `_igpu` reports which
     probes timed out; a TIMED-OUT rocminfo is not evidence about the iGPU
     ISA, so the marketing-name fallback (gfx1100 for a 780M-class name) may
     fire only when rocminfo is ABSENT, never when it went silent — a guessed
     override aimed at the wrong tile (gfx1100 on a gfx1103 box) breaks the
     compile outright. Both hardware-probe timeouts surface in the verdict
     text ("`lspci`/`rocminfo` did not answer within 15s …") instead of the
     old swallowed exception.

3. **A hang is a diagnosable outcome in each module's own taxonomy**
   (`enable` → `RuntimeError` naming tool + bound + wedged-driver hint;
   `validate` → WARN check; `verdict` → degraded verdict with the probe named;
   `engine` bench → "unavailable (no answer in 300 s)" row; installer →
   printed failure + exit 124, the coreutils `timeout` convention).

4. **The invariant is enforced, not remembered.** An AST scan
   (`tests/test_subprocess_timeouts.py`, helper `_unbounded_launches`) fails
   CI on any launch in `xdna_npu/` or `engine/` without a usable bound:
   `run/call/check_call/check_output` need a non-`None` literal `timeout=`;
   `Popen` (which accepts no `timeout=` parameter at all), `os.system`,
   `os.popen` and `subprocess.getoutput` / `getstatusoutput` are refused
   outright -- measured on 3.12 and 3.14, none of those five takes a
   `timeout` parameter. The scan is recursive and resolves aliases and from-
   imports in both directions (`import subprocess as sp`, `from subprocess
   import run as r`, `import os as o`, `from os import system`); what it
   cannot resolve -- a launch behind `getattr`, `functools.partial`, a
   rebound name, `import *`, `__import__` -- is listed as a limit in the
   helper's own docstring rather than left implicit. The helper's discrimination is pinned by a
   synthetic-tree test. `serve/` and `iron/` are frozen records (ADR-0001)
   and out of scope.

## Consequences

- Adding a subprocess launch means choosing its bound from an existing class
  or arguing a new one; "it worked locally" is not a bound.
- `subprocess.run` is the package's single launch API (uniformity and stub
  coverage — the tests stub only `run`). On timeout `subprocess.call` kills
  and reaps the child exactly like `run` (measured, CPython 3.12: `call` is
  `with Popen(...): p.wait(timeout)` + `p.kill()`), so API choice is NOT a
  child-cleanup fact; earlier text claiming otherwise was wrong and has been
  removed.
- Bounds are generous headroom over measured healthy durations, not latency
  tuning; tightening one is a semantic change and belongs in this file.
