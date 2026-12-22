"""The seam between production (`engine/`) and the frozen `serve/` measurement tree.

Importing this module puts the repo's ``serve/`` directory on ``sys.path``. That
is its ONLY job, and it exists so the coupling is a named thing you can grep for
instead of a side effect buried in ``engine/backends.py``.

WHAT IT ENABLES (all lazy, inside function bodies in ``engine/backends.py``)::

    from bf16_backend import Bf16Backend                    # bert384 GEMM pool
    from forward_bf16 import build_bf16_model, forward_bf16 # bert384 forward
    from qwen_backend import QwenBf16Backend                # qwen GEMM pool
    from qwen_forward import find_weights, load_model, load_weights, forward
    from fast_kernel import FastNpuKernel                   # compiled-family GEMM runner (#175)

(#175 extends the allowlist to `fast_kernel`, the kernel RUNNER: the compiled
manifest runtime builds its kernels through `backends.open_npu_kernel` rather
than re-implementing the pooled-BO XRT wrapper.)

WHY THE HACK IS NECESSARY. ``pyproject.toml`` declares ``serve`` as a package, so
``from serve.qwen_forward import ...`` looks like it should need nothing. It does
not work, because the frozen modules import *each other by bare name*:
``serve/qwen_backend.py`` and ``serve/bf16_backend.py`` both say
``from fast_kernel import FastNpuKernel``, which only resolves when the ``serve/``
directory itself is on the path. (Measured: with ``serve`` importable as a package
but the directory absent from ``sys.path``, ``import serve.qwen_backend`` raises
``ModuleNotFoundError: No module named 'fast_kernel'``.) The allowlist of bare
frozen-name imports this seam exists to serve is the ``SEAM_IMPORTS`` constant
below -- one home, consumed by ``tests/test_packaging.py``'s shadowing guard.

WHY NOT JUST FIX THE IMPORTS IN ``serve/`` (ADR-0002, option a). Rewriting those
two lines to ``from .fast_kernel import ...`` would delete the shim and is
architecturally cleaner. Measured scope: the production import closure is 5
modules (``bf16_backend``, ``forward_bf16``, ``qwen_backend``, ``qwen_forward``,
``fast_kernel``) and exactly **2** files need a rewrite — not the ~30 mutual
imports in the whole ``serve/`` tree, which are only used by ``serve/``'s own
benchmarks and are irrelevant to production.

Still rejected, for a narrower reason than "the tree is big": those two files are
the benchmark backends that produced this repo's published numbers, and ADR-0001
makes them append-only so a reader can tell which code produced which figure. A
pure import-path rewrite is semantically identical, but the freeze exists precisely
so that boundary is not punctured "just a little bit" each time it is convenient.
If a future decision lifts the freeze, option (a) becomes the right call and this
module is deleted. See docs/adr/0001-frozen-measurement-records.md and
docs/adr/0002-frozen-serve-import-seam.md.

NOTE ON ORDERING: importing this module performs the effect, and it is idempotent
(a repeated import does not duplicate the path entry). Import it before anything
imports a frozen module. Nothing else in ``engine/`` may insert ``serve/`` into
``sys.path`` itself -- that is what a reviewer checks this file against.
"""

from __future__ import annotations

import sys
from pathlib import Path

# The ONE allowlist of bare frozen-name imports the seam exists to serve
# (ADR-0002); keys are repo-relative file paths, values the serve/ module
# names that file may import bare. tests/test_packaging.py derives its
# shadowing guard from THIS constant -- extending the seam means editing it
# here, never a copy in the test. `fast_kernel` joined the allowlist in #175:
# the compiled-family runtime (engine/npu_bert.py) reaches its kernel objects
# through `engine/backends.py#open_npu_kernel`, so the runner import is still
# on the one consumer site.
SEAM_IMPORTS: dict[str, frozenset[str]] = {
    "engine/backends.py": frozenset(
        ("bf16_backend", "forward_bf16", "qwen_backend", "qwen_forward",
         "fast_kernel")
    ),
}

# <repo>/serve, resolved relative to this file (engine/), not the caller's cwd,
# so the seam works from any working directory.
#
# NOT resolve(): no symlink resolution and no normpath -- a symlinked
# checkout keeps inserting ITS path, and sys.path entries are matched as strings
# (both facts pinned in tests/test_packaging.py on a SYNTHETIZED layout carrying
# a `..` segment AND a symlink -- the machine's own layout cannot distinguish
# them). resolve() would also resolve symlinks and normpath the `..`, both
# wrong; the synthesized-layout pin names each rewrite. (PYTHONPATH entries are
# normalised at interpreter startup -- measured -- so a `..` in __file__ is only
# reachable via a RUNTIME sys.path.insert, which the pin exercises directly.)
#
# No absolute(): __file__ is ALWAYS absolute at the declared floor, so it is
# dead weight -- measured on 3.9 and 3.12, a RELATIVE sys.path entry still yields
# an absolute __file__ (importlib absolutises it). Pinned in tests/test_packaging.py
# so the claim, not a comment, is what keeps this honest if the floor ever moves
# below the version that started absolutising.
FROZEN_SERVE_DIR = str(Path(__file__).parents[1] / "serve")

# Importing this module IS the declaration of the coupling. One mechanism on purpose:
# a separate enable() call beside the import would be a second way to do one thing.
if FROZEN_SERVE_DIR not in sys.path:
    sys.path.insert(0, FROZEN_SERVE_DIR)

# SHADOWING HAZARD (measured, currently dormant). insert(0) puts the frozen
# tree AHEAD of site-packages, so any later bare `import X` whose name also exists
# in serve/ resolves to the frozen file. Checked: none of serve/'s 41 module names
# collide with a stdlib module, and nothing in engine/ or tests/ does such an import
# today. The one live near-miss is serve/embed.py vs xdna_npu/embed.py: a bare
# `import embed` after the seam would silently get the benchmark file -- use
# package-relative imports (from .embed import ...) instead.
#
# WHY position 0, measured: the directory is resolved from __file__, so a checkout
# points at this tree and a wheel at its own copy; when BOTH a wheel install and a
# local checkout are on sys.path, position 0 makes the local tree win (probed with
# a marked fake serve/fast_kernel.py in site-packages -- the repo's file resolved
# instead). NOT the reason: the Arch system site dir contributes no shadowing of
# serve/ names (all 41 checked, zero hits).
