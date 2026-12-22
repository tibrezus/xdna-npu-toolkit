"""The `auto` backend: measure every runnable backend once, keep the winner.

Moved out of `engine/backends.py` (#166): the calibrator is a policy module
(candidate list, probe timing, the keep/drop pool budget, runtime fallback)
over the data-plane backends, not a backend implementation of its own. It
reaches the backends through the `backends` module attribute so a test stub on
`engine.backends.CpuBackend` / `NpuBackend` / `npu_available` is still the seam.
"""
from __future__ import annotations

import statistics
import sys
import time

import numpy as np

from . import backends as _b
from .models import ModelSpec


class AutoBackend:
    """Picks cpu / gpu / npu per (machine, model) by measuring them once.

    On warmup it times a probe batch on every backend this machine can run for
    this model, then caches the winner for the process lifetime. Measuring, not
    guessing, is the point: on XDNA 1 CPU bf16 beats the NPU (#24) and the iGPU
    beats CPU (#25) -- and which of those wins is a property of the machine,
    not of the code.

    Device backends are serial resources (amdxdna serialises kernel execution —
    four GEMMs enqueued together wait in the same time as the same four run
    one at a time, measured; a GPU holds model weights in VRAM), so candidates
    are built and released one at a time during calibration. Only backends
    within FAIL_SLOW_FRACTION
    of the fastest stay live; releasing the rest is what keeps an iGPU + NPU
    combination from exhausting either budget.
    """
    name = "auto"

    # A backend stays live only if it is within this factor of the best
    # measurement. Median-of-3 is stable enough that no wider margin is needed.
    FAIL_SLOW_FRACTION = 0.20

    def __init__(self, spec: ModelSpec, use_compile: bool = False):
        self.spec = spec
        self._use_compile = use_compile
        self._pool: dict[str, object] = {}     # backend name -> live instance
        self._choice = None                    # winner after calibration
        self._chosen = None

    @property
    def dim(self) -> int:
        return self.spec.dim or self._cpu().dim

    def _cpu(self):
        eng = self._pool.get("cpu")
        if eng is None:
            eng = _b.CpuBackend(self.spec)
            self._pool["cpu"] = eng
        return eng

    def _candidates(self) -> list[str]:
        """Backends this machine could run for this model, before measuring."""
        cands = ["cpu"]
        if _b.gpu_available():
            cands.append("gpu")
        if self.spec.npu is not None and _b.npu_available():
            cands.append("npu")
        return cands

    def warmup(self):
        self._choice = self._calibrate()

    def _calibrate(self) -> str:
        """Measure one candidate at a time; keep the ones worth keeping."""
        import statistics

        probe = [
            "the quick brown fox jumps over the lazy dog in the park",
            "machine learning models process text into dense vectors",
            "a cat sleeps quietly on the windowsill all afternoon",
        ]
        measured: list[tuple[str, float, object]] = []
        for name in self._candidates():
            if name == "cpu":
                eng = self._cpu()
            else:
                try:
                    eng = (_b.GpuBackend(self.spec, use_compile=self._use_compile)
                           if name == "gpu" else _b.NpuBackend(self.spec))
                # blind: third-party backend init fails in ANY way (torch
                # asserts, HF downloads, device refusals); "unavailable" is
                # the verdict and the reason+error go to stderr
                except Exception as e:  # noqa: BLE001 -- the `# blind:` block above states WHY the catch is broad; tests/test_blind_handlers.py pins that this handler RECORDS the reason rather than silencing it
                    sys.stderr.write(f"[auto] {name} unavailable ({e}); skipping\n")
                    continue
            try:
                eng.warmup()
                ts = []
                for _ in range(3):
                    t0 = time.monotonic()
                    eng.embed(probe)
                    sync = getattr(eng, "synchronize", None)
                    if sync is not None:
                        sync()
                    ts.append(time.monotonic() - t0)
                measured.append((name, statistics.median(ts), eng))
            # blind: measuring a candidate runs arbitrary model code; any
            # failure means "candidate unusable", the reason+error go to stderr
            except Exception as e:  # noqa: BLE001 -- the `# blind:` block above states WHY the catch is broad; tests/test_blind_handlers.py pins that this handler RECORDS the reason rather than silencing it
                sys.stderr.write(f"[auto] {name} probe failed ({e}); skipping\n")
        if not measured:
            return "cpu"
        best = min(t for _n, t, _e in measured)
        keep = [m for m in measured if m[1] <= max(best, 1e-12) / self.FAIL_SLOW_FRACTION]
        self._pool = {name: eng for name, _t, eng in keep}
        winner = min(keep, key=lambda m: m[1])[0]
        sys.stderr.write(
            "[auto] calibrated: "
            + " ".join(f"{name}={t*1000:.1f}ms" for name, t, _e in measured)
            + f" -> {winner} (pool: {','.join(sorted(self._pool))})\n")
        return winner

    @property
    def chosen(self) -> str:
        """Which backend served the last embed() (the CLI reports auto->chosen).

        Public interface instead of the private `_last_choice` the CLI used to
        read (#166). Falls back to the calibrated winner, then "cpu"."""
        return self._chosen or self._choice or "cpu"

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._choice is None:      # not warmed (direct use); stay on cpu
            self._choice = "cpu"
        # Winner first, then the other live backends: a transient device failure
        # degrades to a correct answer instead of an error.
        order = [self._choice] + [n for n in sorted(self._pool) if n != self._choice]
        for name in order:
            eng = self._pool.get(name)
            if eng is None:
                continue
            try:
                out = eng.embed(texts)
            # blind: degrade-don't-raise contract -- a device/adapter
            # failure must fall back to a correct CPU answer, not kill the
            # request; reason+error go to stderr and `chosen` flips
            except Exception as e:  # noqa: BLE001 -- the `# blind:` block above states WHY the catch is broad; tests/test_blind_handlers.py pins that this handler RECORDS the reason rather than silencing it
                sys.stderr.write(f"[auto] {name} failed ({e}); falling back\n")
                self._pool.pop(name, None)
                self._choice = "cpu"
                continue
            self._chosen = name
            return out
        self._chosen = "cpu"
        return self._cpu().embed(texts)
