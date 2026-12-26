# ADR-0003: two config vocabularies, deliberately not unified

- **Status:** accepted
- **Date:** 2026-12
- **Affects:** every `XDNA_*` env var, any future "centralise config" proposal

## Context

Production and frozen code read overlapping but non-identical environment variables
(see the split list in `CONTEXT.md`). Production: `XDNA_HOME`, `XDNA_GEMM_ROOT`,
`XDNA_SYSTEM_SITE`, `XDNA_DISABLE_GPU`, `XDNA_TORCH_COMPILE`, `XDNA_WEIGHTS_<ALIAS>`,
`XDNA_MODELS_DIR`. Frozen `serve/`: `XDNA_GEMM_ROOT`, `MINILM_GEMM_DIR`,
`MINILM_WEIGHTS`, `QWEN_WEIGHTS`, `XDNA_QWEN_ROOT`, `HF_HOME`, plus `XDNA_HOME`.

The obvious refactor — one `XDNA_` namespace, one config module, all readers
migrated — would require editing frozen files (ADR-0001 forbids it) and would also
silently change which paths a published benchmark resolved to.

## Decision

Keep both dialects. Do not build a unified config layer. Instead:

1. `CONTEXT.md` names every variable and the `file:line` of its reader, so an
   operator can tell which component reads which name without reading code.
2. Production-only variables stay under `XDNA_*` and get read through small, named
   helpers (`engine/backends.py` `compile_requested()`, `gpu_available()`;
   `engine/models.py` `XDNA_HOME`) rather than scattered `os.environ.get` calls.
3. Frozen names may be *aliased* by production (accept the frozen name as an
   input) where that helps an operator, but never *renamed* in place.

## Consequences

- A documented inconsistency is preferred to an undocumented unification: the
  reason two names exist is itself the record of a benchmark path.
- Any new production variable must be added to `CONTEXT.md` in the same PR as the
  code that reads it — the vocabulary list is the gate, and CI cannot enforce it.
- Weight resolution stays duplicated by design (ADR-0002's consequence list).
  Reviewers must not "fix" it.
