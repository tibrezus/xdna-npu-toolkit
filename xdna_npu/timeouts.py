"""One home for the subprocess bounds that more than one module must agree on.

A bound is policy -- "how long may this operation take" -- not a local tuning
knob, so each operation CLASS gets exactly one named fact here. Per-tool
numbers were rejected on purpose (#99 review): ``pacman -Q``, ``lspci``,
``rocminfo`` and ``xrt-smi`` are all the same operation (a read-only inventory
probe of this machine), and the diagnosis printed on expiry names the tool, so
the bound itself is one fact -- five named copies are how "how long is too
long" drifts.

Deliberately NOT centralised (single-site facts stay at their single site):
``INSTALL_TIMEOUT`` lives in ``embed.py`` (an install fact lives with the
AMD-stack module, next to ``AMD_INDEX``; ``cli.py`` imports it from there),
``XRT_SMI_CONFIGURE_TIMEOUT`` in ``enable.py`` (a state write, its own fact),
the interpreter capability probe's 10 in ``runner.py`` (one consumer, #99
review: centralising it would be indirection with no second consumer), the
EP session probe's 240 in ``embed.py``, and ``export_model.py``'s export
run. Moving those here would be indirection without a second consumer.
"""

from __future__ import annotations

# Read-only inventory probes: any external command that only READS
# machine/package state and answers in ~1 s when healthy -- `pacman -Q`,
# `lspci -nn`, `rocminfo`, `xrt-smi examine`, `xrt-smi --version`, `ldd -r`,
# `python3.12 --version`, `uv python dir`, `python -c "import site"`. A hang
# always means a specific wedge (locked package DB, GPU reset, amdxdna stuck
# in a contended hw context), and no diagnostic command may hang its caller,
# so every probe of this class carries this bound (#99). 15 s is ~5x the
# measured healthy worst case -- `xrt-smi examine` answers in ~1-3 s on the
# reference machine (Ryzen 7 7840HS, amdxdna 7.x; enable.py:32 records the
# same range, so the bound is stated against the SLOWEST member, not the
# fastest).
PROBE_TIMEOUT = 15

# One kernel-build step (`xdna-embed compile`, engine/compile.py): the MLIR
# emit, one Peano compile or one aiecc link. Measured healthy cost is ~1-3 s
# per step for a 4096x384x1152 GEMM (aiecc ~3 s); the bound is ~200x that and
# exists so a wedged toolchain ends as a named "did not answer within 600 s"
# instead of hanging the compiler CLI.
COMPILE_TIMEOUT = 600

# One model run in a worker subprocess: a compiled-model embedding
# (runner.run_on_npu / run_on_cpu) and, borrowed for the same workload
# class, the engine's bench re-exec (engine/bench.py). Healthy runs are
# seconds to a couple of minutes on cold caches; the bound exists so a
# wedged run ends as a diagnosable "no answer in 300 s" row instead of
# hanging the caller forever -- it is not latency tuning.
MODEL_RUN_TIMEOUT = 300
