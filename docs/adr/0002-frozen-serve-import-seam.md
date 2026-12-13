# ADR-0002: production reaches frozen `serve/` through one explicit seam

- **Status:** accepted (option **b**); option **a** recorded as rejected
- **Date:** 2026-12
- **Affects:** `engine/backends.py`, `engine/*` imports, `tests/test_engine.py`
- **Issue:** #80 sub-issue #85

## Context

`engine/` needs the compiled-NPU forward code, and per ADR-0001 that code lives in
frozen `serve/` and cannot be edited. The only mechanism that currently makes the
imports work is a module-level side effect. It lived in `engine/backends.py`
until #92 extracted it into `engine/_frozen_seam.py#FROZEN_SERVE_DIR` (option (b)
below) so the side effect has a named, reviewable home; the code is:

```python
FROZEN_SERVE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "serve"
)
if FROZEN_SERVE_DIR not in sys.path:
    sys.path.insert(0, FROZEN_SERVE_DIR)
```

(The block is quoted, not cited, so the checker does not verify it -- kept
current by hand when #92 moved the seam. Quoting drifts silently; a real
`file#token` citation above is what the checker guards.)

Six lazy imports depend on it (`bf16_backend`, `forward_bf16` ×2, `qwen_forward`
×4 names, `qwen_backend`), all inside function bodies. A **second** consumer is
invisible in the dependency graph: `tests/test_engine.py#test_qwen_weights_resolver_precedence` does a bare
`import qwen_forward` and resolves only because importing `engine.backends` already
mutated `sys.path`. A test whose imports depend on another module's import order
is a latent failure: reorder the test file and it becomes an `ImportError` with
no connection to the change that caused it.

`pyproject.toml` already declares `packages = ["xdna_npu", "engine", "serve"]`,
so `serve` is nominally an installed package and the clean form
`from serve.qwen_forward import forward` should need no path surgery at all.
It does not work today because the frozen files import **each other by bare
name** (`serve/qwen_backend.py` and `serve/bf16_backend.py` both do
`from fast_kernel import FastNpuKernel`), which only resolves when the
`serve/` directory itself is on `sys.path`. Measured scope: the production import
closure is 5 modules (`bf16_backend`, `forward_bf16`, `qwen_backend`,
`qwen_forward`, `fast_kernel`) and exactly **2** files would need a rewrite — not
the ~30 mutual imports across all of `serve/`, which only its own benchmarks use
and are irrelevant to production.

## Decision

**Option (b) — keep the shim, make it explicit.** A single named module
(`engine/_frozen_seam.py`) whose only job is to make the frozen tree importable,
whose docstring states what it enables, why the hack is necessary, the measured
scope of option (a), and the shadowing hazard it creates. `engine/backends.py`
imports it at the top of its import block, so the coupling is visible where the
frozen modules are used instead of being an invisible side effect.

**Rejected — option (a): a narrow exception to the freeze.** Editing one import
line per frozen file (`from .fast_kernel import …`) would remove the hack entirely
and is architecturally cleaner. Rejected because ADR-0001 is load-bearing for
this repo's credibility: its published numbers are attributable only while the
code that produced them is untouched, and `serve/` mutual imports are the exact
code those benchmarks ran. The boundary is worth keeping intact rather than
puncturing for one import line. Revisit if a future decision lifts the freeze.

## Consequences

- The coupling becomes **declarable**: `grep -rn _frozen_seam engine/` finds the
  one consumer site, and `grep -rn "serve" engine/*.py` should find no other
  `sys.path` manipulation. Today there were seven lazy frozen imports plus one
  accidental one in the tests, discoverable only by reading `backends.py`.
- `engine` must not gain new bare-name frozen imports that bypass the seam;
  reviewers check against this ADR. `tests/test_engine.py` now declares the
  dependency at the use site rather than relying on the module's import order
  (measured: a bare `import qwen_forward` in a fresh interpreter fails with
  `No module named 'qwen_forward'`).
- The seam is **location-independent**: the directory is derived from the
  importing package (`<pkg>/../serve`), so it resolves from a source checkout *and*
  from an installed wheel — measured in both layouts (a fake site-packages copy
  resolved `qwen_forward` under an installed `serve/` tree -- a
  path in the MEASUREMENT's scratch layout, not a citation into this
  repo, so it is written without the `.py` form the citation checker
  reads). An earlier
  draft of this ADR claimed it "works from a source checkout, not from an installed
  wheel": **wrong**, corrected here rather than silently. Position 0 in `sys.path`
  is what makes the local tree win when both a wheel and a checkout are present
  (also measured).
- Weight resolution remains duplicated on purpose: production has
  `engine/backends.py#_resolve_weights` (`XDNA_WEIGHTS_<ALIAS>` → `XDNA_HOME/weights/<alias>`
  → HF cache) while `serve/qwen_forward.find_weights` has the frozen variant.
  `engine` calls the frozen one for Qwen (so the benchmark path stays identical)
  and its own for bert384. Do **not** "de-duplicate" this by rewriting the frozen
  resolver — that would change which weights a published Qwen number was computed
  over.
