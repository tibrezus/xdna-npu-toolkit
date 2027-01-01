# Contributing

Thanks for helping improve `xdna-npu-toolkit`. This project uses branch-based
development: **issue → branch → green CI → merged PR**. Never commit directly to
`main`.

## Before you change anything

1. Read the design context in [`CONTEXT.md`](CONTEXT.md) and the ADRs under
   [`docs/adr/`](docs/adr/README.md), and the task docs in
   [`docs/README.md`](docs/README.md).
2. Find or open an issue describing the change
   ([issue templates](.github/ISSUE_TEMPLATE/)). One issue per defect class.
3. Branch from `main` as `<type>/<issue#>-<slug>` (for example
   `feat/123-add-flag`).

## Local checks (must be green before every push)

The declared commands in [`AGENTS.md`](AGENTS.md) are the local mirror of CI:

```bash
# lint — run each scope separately and check its own result
ruff check xdna_npu tests
ruff check engine
ruff check --select F iron serve
ruff check scripts
ruff check packaging

# unit/integration suite + coverage ratchet
python -m pytest -q tests
python -m pytest -q --cov=engine --cov=xdna_npu --cov-report=term-missing \
  --cov-report=json:cov.json --cov-fail-under=97.58 tests
python scripts/check_coverage_slack.py --json cov.json

# generated docs and citations
python scripts/check_doc_citations.py
python scripts/gen_kernel_manifest.py --check
python scripts/gen_capability_matrix.py --check
python scripts/gen_compatibility_matrix.py --check
python scripts/gen_cli_docs.py --check
```

Notes:

- `serve/` and `iron/` are frozen measurement records (ADR-0001): only
  `ruff --select F` there, and do not rewrite historical measurements.
- Generated docs (`docs/kernel-library.md`, `docs/kernel-manifest.json`,
  `docs/capability-matrix.md`, `docs/compatibility.md`, `docs/man/`,
  `completions/`) are produced from `xdna_npu/*.py` and `scripts/gen_*.py` —
  edit the source and regenerate; never hand-edit generated files.
- Every behavior change needs unit tests; integration tests for touched paths.
  Mutate a new guard to prove it can fail before declaring it done.
- Update `CONTEXT.md` module LOC/citations and the coverage floor in all three
  homes (`.github/workflows/ci.yml`, `AGENTS.md`,
  `tests/test_agent_declared_commands.py`) when production statements move.
- The Python floor is `>=3.9` for shipped modules and tests/scripts; keep new
  code 3.9-compatible (no `match`, no runtime `X | Y` annotations without
  `from __future__ import annotations`).

## Pull requests and releases

Open one PR per issue with `Fixes #<n>` in the commit/PR body, keep CI green
(`lint`, `test`, `floor-band`), and use the repository's squash merge. Release
steps, tag rules, verification commands and rollback are documented in
[`RELEASING.md`](RELEASING.md); security reporting is in
[`SECURITY.md`](SECURITY.md).

By contributing you agree that your contributions are licensed under the
project's MIT license (`LICENSE`).
