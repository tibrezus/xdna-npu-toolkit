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
the EP session probe's 240 in ``embed.py``, and ``export_model.py``'s export
run. Moving those here would be indirection without a second consumer.
"""

from __future__ import annotations

# Read-only inventory probes: any external command that only READS
# machine/package state and answers in ~1 s when healthy -- `pacman -Q`,
# `lspci -nn`, `rocminfo`, `xrt-smi examine`, `xrt-smi --version`, `ldd -r`,
# `python3.12 --version`, `uv python dir`, `python -c "import site"`. A hang
# always means a specific wedge (locked package DB, GPU reset, amdxdna stuck
# in a contended hw context), and no diagnostic command may hang its caller,
# so every probe of this class carries this bound (#99). 15 s is ~15x the
# observed healthy worst case (~1 s) on the reference machine (Ryzen 7
# 7840HS, amdxdna 7.x).
PROBE_TIMEOUT = 15

# The interpreter capability probe `python -c "import transformers,
# onnxruntime"` (runner.cpu_python_with_transformers). NOT a PROBE_TIMEOUT
# member: a heavyweight import is legitimately seconds-slow (warm `import
# torch` measured 0.8 s here; cold, and with transformers, several seconds
# more) -- an order of magnitude above the ~1 s inventory probes, so the
# 15x-headroom rationale above does not transfer. 10 s bounds a broken or
# hung interpreter without failing a cold healthy one; it is the bound the
# finder has always used (pinned by test_runner_enable.py).
IMPORT_PROBE_TIMEOUT = 10

# One model run in a worker subprocess: a compiled-model embedding
# (runner.run_on_npu / run_on_cpu) and, borrowed for the same workload
# class, the engine's bench re-exec (engine/cli.py). Healthy runs are
# seconds to a couple of minutes on cold caches; the bound exists so a
# wedged run ends as a diagnosable "no answer in 300 s" row instead of
# hanging the caller forever -- it is not latency tuning.
MODEL_RUN_TIMEOUT = 300
