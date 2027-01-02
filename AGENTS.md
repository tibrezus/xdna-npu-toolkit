---
title: xdna-npu-toolkit
---

<!-- BEGIN dev-workflow (managed by the dev-workflow skill — re-run `adopt` to update) -->
## Development Workflow

This project uses **branch-based development**. No change lands on the
default branch directly.

**Cardinal rule** — load and follow the `dev-workflow` skill
(`/skill:dev-workflow`) before any change; every change flows
**issue → branch → green CI → merged PR**.

- No `git commit`/`git push` to the default (`main`); no
  `--force`/`--force-with-lease` to it — absolute on Codeberg
  (`main`/`master` never overwritten); rebase the feature branch onto the
  default before merging; never change platform rules (branch protection,
  force-push settings, merge-strategy constraints) to work around a merge.
- Never merge a PR whose CI is red; a change is done only when merged and
  green on the default. Only optimal implementations are accepted — no
  workarounds at any level (code, tests, CI, tooling, config); a blocked fix
  is surfaced on the issue, not routed around.
- The full pipeline and the adversarial review run **once, at ready
  declaration**, on the rebased head SHA; every earlier push runs the fast
  tier only. `dw_merge_readiness` verifies the chain (fast + full + review at
  the same SHA) before any merge.

**Local-first.** The fast tier (lint, build, unit tests) is a local *mirror*:
green locally before **every** push — first push and every re-push alike
(`dw_preflight`; a step it reports *not detected* is run by hand). CI re-runs
the mirror on a clean runner to catch environment drift, not to discover
breakage — a laptop-catchable red there is wasted CI budget. Only checks that
cannot or must not run locally are CI-first: external-service integration and
runner-class benchmarks cannot run locally; **GPU workloads must not** — CI
hosts share GPUs and a local GPU run contends with CI and breaks it (CI-only
by policy, GPU or no GPU). Depth: skill's `references/test-policy.md`.

**CI discipline.** Green means the **test suite** passes, not that it builds.
Unit tests are mandatory for every behavior added or altered; extend the
integration suite for touched paths (never shrink it); tests run in CI, not
only locally (`tdd` skill for writing them). CI instrumentation evolves with
the project: no throwaway script — run the AGENTS.md-declared runner locally and wire
every new test/tool/job into CI. Consolidation is the default: before creating
a tool, CI job, or wiki page, check for an equivalent (`scripts/`, `tools/`,
`bench/`) and extend it; extend the existing suite, never a parallel one. A CI
**purpose runs once**: audit the entire CI surface (all workflow files plus
runners CI invokes — committed runners, Makefile targets) for a check
achieving the same purpose; if found, move it (manual → always-on CI,
local-only → wired into CI, fast → slow tier), never add it twice, and state
the audit on the PR. Checks are never removed — only re-homed;
`dw_ci_conformance "origin/$(dw_default_branch)"` enforces this and genuine
obsolescence is justified to the reviewer. CI conformance (five invariants):
**I1** check equivalence, **I2** matrix coherence, **I3** justified
non-suitability (`not-suitable:` markers), **I4** no silent divergence, **I5**
naming consistency (kebab tokens, contexts decompose to tokens, no free-text
expansions); run it after any commit touching workflow files. No coupling
between components unless part of the intended architecture — unavoidable,
undocumented coupling is wiki-recorded before merge. Measurements (benchmarks,
A/B, quality evals) live in CI as a reusable slow-tier job
(`workflow_dispatch`), one harness with many invocations (composite actions /
reusable workflows), never copy-pasted jobs. Depth: skill's
`references/ci-wiring.md`, `references/test-policy.md`, `references/coupling.md`,
`references/invariants.md`, `references/mcdc.md`.

### Project configuration

- **Platform:** `github`
- **Default branch:** `main`
- **Branch naming:** `<type>/<issue#>-<slug>` — the issue number MUST appear so the
  branch and issue stay linked.
- **Milestone convention:** `current`
- **CI watch:** `dw_watch_ci <PR>  (bounded: 10-min budget, 30-s refresh, live; budget hit = broken → diagnose)`
- **Test command:** `python -m pytest -q tests`
- **Lint command:** `ruff check xdna_npu tests && ruff check engine && ruff check --select F iron serve && ruff check scripts && ruff check packaging`
- **Build command:** `none`
- **Coupling policy:** `strict` — `strict` (default) /
  `documented-exceptions` / `legacy`.
- **Safety level:** `none` — `none` (default) / `mcdc`: every
  boolean decision in changed code achieves MC/DC.
- **Merge method:** `squash`
- **Full pipeline:** `none` — slow tier dispatched at ready
  declaration; `none` = the fast tier is the pipeline; on Forgejo set the
  workflow *name* if it differs from the filename.
- **CI conformance:** `advisory` — `advisory` (default) / `strict`
  (`.ci-conformance` contains `strict`: violations fail the gate).

### Before every change

1. **Consult the wiki** (`/skill:llm-wiki`, `consult`/`read`) for documented
   design — entities, concepts, ADRs — before framing; this is what "no
   undocumented coupling" judges against.
2. **Resolve the issue — open AND closed, relevance first.** Reuse any ticket
   covering the class; mint only when none does (one ticket per defect class;
   a recurrence references the original).
3. **Branch tied to the issue** by number off the default; assign a milestone
   per convention (no milestones → skip).
4. **Make the change with its tests** — unit mandatory, integration extended;
   audit CI for a same-purpose check before adding one; commit `Fixes #<n>` /
   `Refs #<n>`; document new coupling in the wiki first.
5. **Simplify** the full diff — no dead code, redundant abstractions, or
   speculative generality.
6. **Green locally before every push** (`dw_preflight`: lint + build + tests),
   then open the PR **once** — the PR is the expensive step that triggers CI.
7. **Declare ready:** rebase; `dw_trigger_full_pipeline` (sets the
   `full-pipeline` label) on that SHA and watch it green; `dw_request_review`
   when armed, wait for APPROVE.
8. **Merge only when `dw_merge_readiness` passes** — then delete the branch and
   close the issue.

**Review-thread close-out (Forgejo).** Resolve the thread a fix addresses
(`fj review resolve <PR> <COMMENT-ID>`) — the resolved marker IS the close-out,
the reviewer verifies the fix in the diff. Reply once per thread on the SAME
anchored comment (`fj review reply <PR> <COMMENT-ID> --body "path:line → fix
SHA + one-line rationale"`) as the round record; never open new snippet
comments (each starts a NEW thread). The reviewer — not the dev — closes
threads it did not author and queries `fj review comments <PR> <REVIEW>`
(resolved markers), not the host UI's lagging state. Client floor:
`fj __complete review` must list `resolve|reply|comments`; on a stale `fj`
surface the gap, never fall back to separate comments. Depth: skill's
`references/review-threads.md` (hard rule 0).

A direct commit to the default branch requires an explicit user instruction,
recorded on the issue.
<!-- END dev-workflow -->

## Platform hygiene (not skill-managed)

**Always `--body-file`, and assert after writing.** A body passed as an inline
shell string can be mangled into a literal temp path that the API accepts
silently — this repo has 16 issues and 5 comments whose text is gone
permanently (#47). So every `issue create|edit|comment` / `pr create|edit`
is followed by a read-back assertion before the number is used:

```bash
body=$(gh issue view "$N" --json body --jq '.body')
[ -n "$body" ] && [ "${body#\@}" = "$body" ] || { echo "BODY MANGLED: re-run gh issue edit $N --body-file <file>"; exit 1; }
```

If the read-back fails, fix the body immediately (`gh issue edit --body-file`)
and note on the issue that the text was reconstructed rather than inventing
the original wording.

### Declared commands — the why (kept here because adopt cannot reach it)

`adopt` rewrites everything between the dev-workflow BEGIN/END markers from
the skill template; only the backticked command values survive a re-adopt
(`scripts/adopt.sh` case 2 splices the whole rendered block in). So the
in-block declaration lines stay bare, and this section is the one home for
the reasoning behind them — `tests/test_agent_declared_commands.py` pins each
fact here and forbids it inside the block.

- **Test** `python -m pytest -q tests` — CI's pass step, verbatim, so the
  local mirror cannot disagree with CI about what running the suite means.
  CI-side checks are pinned, not silently dropped: the coverage ratchet
  `--cov-fail-under=97.86` (#104; #119, #124, #134, #146, #175, #176, #177,
  #178, #179, #180, #21, #198, #205, #207, #209, #210, #211, #222, #223, #225, #227 and #233 raised it to the measurement on their trees; #127's
  move is why #124 re-measured; #134
  ends that same step with `scripts/check_coverage_slack.py`, which fails when
  the floor sits more than one statement under the measurement, and #141
  made that measurement machine-independent — validate_stack used to probe
  the host, so the dev box and CI covered 7 different statements on the
  same tree)
  instruments the same suite under pytest-cov
  (a CI-side dependency), and the `xdna-npu --help` / `xdna-embed --help`
  smokes need installed console scripts — locally those two entry points are
  `tests/test_cli.py` and `tests/test_engine_cli.py`.
- **Lint** — mirrors ci.yml's ruff steps one-for-one, in CI's order (the test
  asserts ordered equality in both directions). `serve/` and `iron/` stay on
  the `F` subset only (ADR-0001: frozen measurement records — a style sweep
  there churns proven benchmark scripts with no behavioural gain). `scripts/`
  and `packaging/` are dev tooling CI itself runs, so both get the full rule
  set (#108, #177).
- **Build** `none` — CI-first by decision: ci.yml's test job builds the
  project from source (`pip install --upgrade ".[serve]" …`, `pip install --upgrade . pytest`),
  so a build break is caught on every push; the #106 dynamic-version and
  #97 `py.typed` packaging facts are asserted against installed metadata and
  `pyproject.toml`, which that build produces. A local builder in the
  preflight runs immediately before pytest and leaves `build/` + `*.egg-info`
  residue importable as metadata — the exact mechanism that once faked a
  version check (#111) — so the honest declaration is no local build. If CI
  ever gains a dedicated build step, declare that builder and the test flips
  with it. Clean `build/`, `*.egg-info` and `.coverage` before any hand-run
  of the suite. Session overrides for all three commands:
  `CI_TEST_COMMAND` / `CI_LINT_COMMAND` / `CI_BUILD_COMMAND`.

