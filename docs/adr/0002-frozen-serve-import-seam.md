# ADR-0002: production reaches frozen `serve/` through one explicit seam

- **Status:** accepted (option **b**); option **a** recorded as rejected
- **Date:** 2026-12
- **Affects:** `engine/backends.py`, `engine/*` imports, `tests/test_engine.py`
- **Issue:** #80 sub-issue #85

## Context

`engine/` needs the compiled-NPU forward code, and per ADR-0001 that code lives in
frozen `serve/` and cannot be edited. The only mechanism that currently makes the
imports work is a module-level side effect in `engine/backends.py:59-61`:

```python
_SERVE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "serve")
if _SERVE not in sys.path:
    sys.path.insert(0, _SERVE)
```

Six lazy imports depend on it (`bf16_backend`, `forward_bf16` ×2, `qwen_forward`
×4 names, `qwen_backend`), all inside function bodies. A **second** consumer is
invisible in the dependency graph: `tests/test_engine.py:676` does a bare
`import qwen_forward` and resolves only because importing `engine.backends` already
mutated `sys.path`. A test whose imports depend on another module's import order
is a latent failure: reorder the test file and it becomes an `ImportError` with
no connection to the change that caused it.

`pyproject.toml` already declares `packages = ["xdna_npu", "engine", "serve"]`,
so `serve` is nominally an installed package and the clean form
`from serve.qwen_forward import forward` should need no path surgery at all.
It does not work today because the frozen files import **each other by bare
name** (`serve/forward_bf16.py` imports `fast_kernel`), and making them
self-relative means editing frozen files.

## Decision

**Option (b) — keep the shim, make it explicit.** A single named module
(`engine/_frozen_seam.py`) whose only job is to make the frozen tree importable,
with a docstring stating what it enables, why the hack is necessary, and that it
exists because frozen files import by bare name. `backends.py` and the test that
leans on it both reference the seam by name, so the dependency is visible at each
call site instead of being an import-order accident.

**Rejected — option (a): a narrow exception to the freeze.** Editing one import
line per frozen file (`from .fast_kernel import …`) would remove the hack entirely
and is architecturally cleaner. Rejected because ADR-0001 is load-bearing for
this repo's credibility: its published numbers are attributable only while the
code that produced them is untouched, and `serve/` mutual imports are the exact
code those benchmarks ran. The boundary is worth keeping intact rather than
puncturing for one import line. Revisit if a future decision lifts the freeze.

## Consequences

- The coupling becomes **declarable**: anyone importing frozen code must
  `from ._frozen_seam import ...` (or call its setup), so `git grep` finds every
  consumer. Today there are six lazy imports plus one accidental one, and only a
  careful reading of `backends.py` reveals them.
- `engine` must not gain new bare-name frozen imports that bypass the seam;
  reviewers check against this ADR.
- The seam is repo-location-dependent (`<pkg>/../serve`), so it works from a
  source checkout, not from an installed wheel. That is already true today
  (`sys.path.insert` of a repo-relative path); no regression. If installed-package
  use becomes a requirement, that needs a new decision — the frozen import graph
  is the blocker, not the path maths.
- Weight resolution remains duplicated on purpose: production has
  `engine/backends.py:292-300` (`XDNA_WEIGHTS_<ALIAS>` → `XDNA_HOME/weights/<alias>`
  → HF cache) while `serve/qwen_forward.find_weights` has the frozen variant.
  `engine` calls the frozen one for Qwen (so the benchmark path stays identical)
  and its own for bert384. Do **not** "de-duplicate" this by rewriting the frozen
  resolver — that would change which weights a published Qwen number was computed
  over.
