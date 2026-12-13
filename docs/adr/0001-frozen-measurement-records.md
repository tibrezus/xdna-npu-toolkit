# ADR-0001: `serve/` and `iron/` are frozen measurement records

- **Status:** accepted
- **Date:** 2026-12
- **Affects:** CI lint scope, every future refactor proposal

## Context

`serve/` (2700 LOC) holds the benchmark and experiment scripts that produced this
repo's published performance numbers; `iron/` holds the kernel designs, their build
artifacts, and the results write-ups in `iron/results/`. These are not library
code — they are *evidence*. A number quoted in `iron/results/*.md` or in the wiki
is only attributable if the code and artifacts that produced it are still there
unchanged.

This repo has repeatedly corrected its own published claims
(`npu-capability-coverage.md` alone has been corrected three times, including one
retraction of my own measurement). Those corrections are only possible because the
prior measurement is preserved verbatim rather than tidied. Refactoring a
measurement script destroys exactly the property that makes its numbers auditable:
a reader can no longer tell which code produced which number.

## Decision

Treat `serve/` and `iron/` as append-only. Fixes and corrections land as
**new** documents or new files; existing measurement files are not restyled,
restructured, or "modernised". Two exceptions are permitted and recorded:

1. correcting a **false claim** in a results document, with the retraction kept
   visible (done at least five times this cycle);
2. lint-scope changes that touch no logic.

CI encodes the boundary so it is not a matter of discipline: `.github/workflows/ci.yml`
runs the full ruff rule set on `engine` but only `ruff check --select F iron serve`
(F = undefined names / unused imports, i.e. bug-catching only). A style sweep there
would churn proven benchmark scripts for no behavioural gain.

## Consequences

- **Hardcoded paths and env names inside `serve/` / `iron/` stay.** They are
  part of the record (`/projects/xdna-iron`, `MINILM_WEIGHTS`, …). Any inventory
  that finds "hardcoding" in production must stop at the package boundary —
  see `CONTEXT.md`, which inventories production only.
- Production cannot fix frozen code, so coupling to it must be *documented*
  rather than removed → ADR-0002.
- Deleting anything here requires a human decision: the file may be the sole
  surviving artifact of a measurement. `iron/` did in fact once yield a
  recovered recipe from artifacts that survived a bad rebuild
  (`iron/results/qwen-kernel-rebuild-attempt.md`) — deleting artifacts destroys
  the only way back.
- New benchmarks go in `serve/` as new files with the same caveat conventions;
  results write-ups go in `iron/results/` with file:line provenance.
