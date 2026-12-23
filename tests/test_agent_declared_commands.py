"""AGENTS.md's declared commands are the local CI mirror (gate 9).

`#113`: the Test command was filled in, but Lint and Build were still the
adopt template's placeholder text, so the preflight had nothing to run for
lint and the local mirror silently covered only tests. The consequence of an
undeclared mirror is that lint breakage is discovered in CI -- exactly what
Local-first forbids -- and nobody records which ruff invocation is the
project's.

So the declaration is checked the same way CONTEXT.md's citations are (#100):
drift in the prose that is supposed to keep the system honest is a failure,
not a preference.

Two structural facts this file pins (both measured, not assumed):

* adopt's own value capture (`_dw_cfg_declared` in the dev-workflow skill's
  scripts/adopt.sh) reads ``^- **<Label> command:** `([^`]*)``` -- the FIRST
  backticked span, with backticks inside a value unrepresentable -- and a
  re-adopt replaces everything between the BEGIN/END markers with the skill
  template, preserving only the backticked values. So the parser here MUST
  be backtick-span-delimited (trailing prose on the line is adopt's template
  text, regenerated on every re-adopt, never part of the declaration), and
  every load-bearing rationale must live BELOW the END marker or the next
  re-adopt silently deletes it.
* ci.yml run steps come in three shapes -- inline (``- run: cmd``), named
  (``- name: x`` with ``run:`` on its own line) and block scalars
  (``run: |`` / ``run: >-``) -- and a parser that only matches
  ``- run: <one line>`` silently under-reads the workflow. Every equality
  check below is therefore only as honest as the parser, so the parser's
  completeness is itself tested.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys

import pytest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def declared(label: str, text: str | None = None) -> str:
    """The backticked value after ``- **<label> command:**`` in AGENTS.md.

    Matches adopt's own capture shape (scripts/adopt.sh `_dw_cfg_declared`):
    the FIRST backticked span on the line, and nothing else. Trailing prose
    after the closing backtick is template text a re-adopt regenerates, never
    part of the declaration; a backtick inside a value is unrepresentable
    (adopt's sed truncates at the first one), so the value grammar is
    "no backticks, no newlines".
    """
    if text is None:
        text = (REPO / "AGENTS.md").read_text()
    m = re.search(rf"^- \*\*{label} command:\*\* `([^`\n]+)`", text, flags=re.M)
    assert m, (
        f"AGENTS.md has no `- **{label} command:** `value`` line in adopt's "
        "grammar (first backticked span). adopt cannot read the declaration "
        "either -- _dw_cfg_declared uses the same shape -- so re-adopt would "
        "seed a placeholder over whatever is on that line."
    )
    return m.group(1)


# ── ci.yml run-step extraction ──────────────────────────────────────────────

RUN_LINE = re.compile(r"^(\s*)(?:- )?run:(?: (.+))?$")
BLOCK_INTRO = {"|", "|-", "|+", ">", ">-", ">+"}


def ci_run_values(wf: str) -> list[str]:
    """Every `run:` value in a GitHub Actions workflow, in file order.

    Covers the three step shapes CI actually uses: inline (``- run: cmd``),
    named (``- name: x`` with ``run:`` on the next line) and block scalars
    (``run: |``, ``run: >-`` -- continuation lines are indented deeper than
    the key). Returns one shell text per step; use shell_parts() to split it.
    """
    lines = wf.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        m = RUN_LINE.match(lines[i])
        if not m:
            i += 1
            continue
        key_indent = len(m.group(1))
        inline = (m.group(2) or "").strip()
        if inline and inline not in BLOCK_INTRO:
            out.append(inline)
            i += 1
            continue
        # block scalar (or a bare `run:` key): consume the deeper-indented
        # continuation lines wholesale, so a `run:`-shaped line inside the
        # block is content, not a new step.
        chunk: list[str] = []
        j = i + 1
        while j < len(lines):
            line = lines[j]
            if not line.strip():
                j += 1
                continue
            if len(line) - len(line.lstrip()) <= key_indent:
                break
            chunk.append(line.strip())
            j += 1
        if chunk:
            out.append("\n".join(chunk))
            i = j
        else:
            i += 1
    return out


def shell_parts(step: str) -> list[str]:
    """Split a run value into its shell commands (newlines and `&&`)."""
    parts: list[str] = []
    for chunk in step.splitlines():
        parts.extend(p.strip() for p in chunk.split("&&"))
    return [p for p in parts if p]


def ci_job_lines(wf: str, job: str) -> str:
    """One top-level job's slice of the workflow (its `  <job>:` key onward)."""
    lines = wf.splitlines()
    start = next(
        (i for i, ln in enumerate(lines) if re.match(rf"^  {job}:\s*$", ln)), None
    )
    assert start is not None, f"no `  {job}:` job in the workflow"
    end = next(
        (i for i in range(start + 1, len(lines)) if re.match(r"^  \S", lines[i])),
        len(lines),
    )
    return "\n".join(lines[start:end])


def ci_workflow() -> str:
    return (REPO / ".github" / "workflows" / "ci.yml").read_text()


# ── the declarations themselves ─────────────────────────────────────────────


def test_declared_commands_are_not_adopt_placeholders():
    for label in ("Lint", "Build", "Test"):
        value = declared(label)
        assert not value.startswith("("), (
            f"{label} command is still adopt's placeholder text: {value!r} -- "
            "an undeclared mirror means lint/build breakage is found in CI, "
            "which the Local-first rule forbids (#113)"
        )


def test_declared_value_is_the_backticked_span_not_the_line():
    """declared() must see the value adopt preserves, not everything to
    end-of-line. adopt writes template prose AFTER the value (every re-adopt
    re-prints it), and that prose may itself contain `none` or a real
    command -- neither is the declaration. Measured on the pre-fix parser:
    `Build command: `uv build --wheel` -- declared, not `none`: ...` parsed
    as the whole line, so a literal `none` later in the prose was invisible
    and a real command earlier in the prose counted as declared."""
    # `none` FIRST in the prose, the real command later: the parser must see
    # `none`, not the command.
    none_first = (
        "- **Build command:** `none` -- CI builds via `pip install .`; "
        "was: `uv build --wheel`\n"
    )
    assert declared("Build", none_first) == "none"
    # a real command with trailing prose: the prose is not part of the value.
    with_prose = (
        "- **Lint command:** `ruff check .` -- mirrors CI's lint steps\n"
    )
    assert declared("Lint", with_prose) == "ruff check ."
    # adopt's placeholder form stays detectable.
    placeholder = (
        "- **Test command:** `(declare the test command here, or none if "
        "CI-only by design)`\n"
    )
    assert declared("Test", placeholder).startswith("(")


def test_lint_and_test_are_real_local_commands():
    # `none` is adopt's marker for "no local suite"; for Lint/Test that would
    # disable the local mirror entirely -- the defect this file exists for.
    for label in ("Lint", "Test"):
        assert declared(label) != "none", f"{label} command declared 'none'"


def test_build_is_deliberately_none_because_ci_builds():
    """Build is CI-first by decision, recorded in AGENTS.md below the managed
    block. Two facts make the decision checkable here instead of prose:

    * the declaration really is `none` -- a declared local builder runs in
      dw_preflight immediately before pytest and leaves `build/` +
      `*.egg-info` residue importable as metadata, the exact mechanism behind
      #111's faked version check;
    * CI's test job really does build the project from source, so a build
      break is still caught on every push (the `pip install .` install lines).
    """
    assert declared("Build") == "none", (
        "Build must stay `none` (CI-first: ci.yml's test job builds via "
        "`pip install .`) unless CI gains a dedicated build step -- then "
        "declare that builder here. A local builder in the preflight "
        "re-creates #111's importable-residue hazard."
    )
    builds = [
        p
        for s in ci_run_values(ci_workflow())
        for p in shell_parts(s)
        if re.match(r"pip install (?:\S+ )*\.( |$)", p)
    ]
    assert builds, (
        "ci.yml no longer installs the project from source, so the 'Build: "
        "none' justification is void -- add the build back to CI and declare "
        "the builder, or revert to a declared local builder. A justification "
        "that nothing checks is prose, not a decision."
    )


# ── lint: one-for-one with CI, in CI's order ────────────────────────────────


def test_declared_lint_equals_ci_ruff_invocations_in_order():
    """The declaration mirrors ci.yml's ruff steps one-for-one, in CI's
    order, compared as ORDERED lists in BOTH directions.

    A set-membership check (`invocation in declared_string`) cannot see
    reordering, a stale extra declaration, or a prefix collision
    (`ruff check scripts_extra` contains `ruff check scripts`), so none of
    those may pass. The declaration must also be ruff-only: no other tool's
    scope may ride the Lint line. And the job must not contain anything this
    check silently ignores -- a renamed runner (`uvx ruff ...`) would
    otherwise drop out of the comparison invisibly.
    """
    wf = ci_workflow()
    lint_job = ci_job_lines(wf, "lint")
    ci_ruff = [
        p for s in ci_run_values(lint_job) for p in shell_parts(s)
        if p.startswith("ruff check")
    ]
    assert ci_ruff, "no ruff step found in ci.yml's lint job -- parser broken"
    ignored = [
        p for s in ci_run_values(lint_job) for p in shell_parts(s)
        if not (p.startswith("ruff check") or p.startswith("pip install"))
    ]
    assert not ignored, (
        f"ci.yml's lint job runs steps this check ignores: {ignored} -- "
        "extend the comparison; a silently-skipped step is an invisible miss"
    )
    declared_ruff = [p.strip() for p in declared("Lint").split("&&")]
    non_ruff = [p for p in declared_ruff if not p.startswith("ruff check")]
    assert not non_ruff, (
        f"non-ruff commands on the declared Lint line: {non_ruff} -- the "
        "Lint line declares the lint scope, nothing else"
    )
    assert ci_ruff == declared_ruff, (
        "the declared Lint command and ci.yml's ruff invocations diverged "
        "(content or order):\n"
        f"  ci.yml:   {ci_ruff}\n"
        f"  declared: {declared_ruff}\n"
        "the declaration must mirror CI one-for-one, in CI's order"
    )


def _rule_set(part: str) -> str | None:
    """The value of `--select` in a ruff invocation (both `--select F` and
    `--select=F`), or None when the step names no rule set."""
    tokens = part.split()
    for i, t in enumerate(tokens):
        if t == "--select":
            return tokens[i + 1] if i + 1 < len(tokens) else ""
        if t.startswith("--select="):
            return t.split("=", 1)[1]
    return None


def test_declared_lint_respects_the_frozen_boundary():
    """ADR-0001: serve/ and iron/ are frozen measurement records, so EVERY
    declared step that names one must carry EXACTLY the F subset -- parsed
    as the flag's own value, not a substring (`--select F` is a prefix of
    `--select F,E,W`; the substring check let a style sweep pass)."""
    parts = [p.strip() for p in declared("Lint").split("&&")]
    for frozen in ("serve", "iron"):
        steps = [
            p for p in parts
            if any(t.rstrip("/") == frozen for t in p.split())
        ]
        assert steps, f"{frozen} missing from the declared lint command entirely"
        for p in steps:
            rs = _rule_set(p)
            assert rs is not None, (
                f"{frozen} linted without an explicit rule set; ADR-0001 "
                f"freezes it to the F subset: {p}"
            )
            assert rs == "F", (
                f"{frozen} must be linted with exactly the F subset "
                f"(ADR-0001), got rule set {rs!r}: {p}"
            )


# ── test: the honest local form of CI's test purpose ────────────────────────

# CI-side checks of the test job, each with the reason it is not mirrored
# locally. Pinned by name and kept fresh by the test below: a pin ci.yml no
# longer runs is a stale excuse, and a CI check absent from both the
# declaration and this set is a silent mirror gap.
CI_ONLY_TEST_STEPS = {
    # coverage ratchet (#104, raised to each tree's measurement by #119, #124
    # and #134): instruments the SAME suite; --cov-fail-under needs pytest-cov,
    # a CI-side dependency, and the floor is RE-MEASURED on the tree that
    # carries it -- the measured total moves both ways (deleting covered
    # statements lowers it), so this pin tracks the step, not a direction.
    # Since #134 the step ENDS by chaining the floor's FRESHNESS half
    # (scripts/check_coverage_slack.py): pinned below as its own CI check so
    # deleting it from the step goes RED rather than silently loosening
    # the ratchet.
    "python -m pytest -q --cov=engine --cov=xdna_npu --cov-report=term-missing "
    "--cov-report=json:cov.json --cov-fail-under=95.85 tests",
    "python scripts/check_coverage_slack.py --json cov.json",
    # entry-point smokes need the console scripts installed; locally the same
    # surface is exercised by tests/test_cli.py (xdna-npu) and
    # tests/test_engine_cli.py (xdna-embed).
    "xdna-npu --help > /dev/null",
    "xdna-embed --help > /dev/null",
}


def test_ci_actions_are_on_the_latest_majors():
    """Workflow action pins are dependencies too (#191).

    Keep these on the current major tags: actions/checkout v7 and
    actions/setup-python v7 are the latest as of 2026-12-23. A silent
    downgrade (or a missed bump) goes RED here.
    """
    wf = ci_workflow()
    for action, expected in (("actions/checkout", "v7"),
                             ("actions/setup-python", "v7")):
        tags = re.findall(rf"uses: {re.escape(action)}@(\S+)", wf)
        assert tags, f"ci.yml does not use {action} -- parser broken"
        assert all(t == expected for t in tags), (
            f"ci.yml pins {action} at {sorted(set(tags))}, expected {expected}"
        )
    all_uses = re.findall(r"uses: (\S+)", wf)
    assert {u.split("@")[0] for u in all_uses} == {
        "actions/checkout", "actions/setup-python"}, all_uses


def test_every_ci_install_upgrades_to_latest_libraries():
    """Every package-install command in ci.yml must pass --upgrade.

    These jobs run on self-hosted runners with a shared setup-python toolcache:
    without --upgrade, `pip install <pkg>` is a no-op whenever an older version
    is already present, so the suite silently runs against stale libraries
    while pyproject declares unpinned "latest" dependencies (#191). The floor
    job's uv installs are pinned too (fresh venv today, but the flag keeps the
    contract uniform if provisioning changes).
    """
    installs = [
        p
        for s in ci_run_values(ci_workflow())
        for p in shell_parts(s)
        if re.match(r"(?:uv )?pip install\b", p)
    ]
    assert installs, "no package-install commands found in ci.yml -- parser broken"
    missing = [p for p in installs if "--upgrade" not in p]
    assert not missing, (
        f"ci.yml installs without --upgrade (can stay on stale toolcache "
        f"libraries): {missing}"
    )


def test_declared_test_mirrors_ci_test_job_in_order():
    """The Test declaration is CI's test purpose, mirrored locally exactly
    where local can honestly run it (`python -m pytest -q tests`, CI's pass
    step). Ordered, both directions: every declared invocation must run in
    CI with identical args (bare `pytest` is not the mirror), and every CI
    check must be either declared or pinned CI-only with a reason."""
    ci_checks = [
        p
        for s in ci_run_values(ci_job_lines(ci_workflow(), "test"))
        for p in shell_parts(s)
        if not p.startswith("pip install")  # provisioning, not a check
    ]
    assert ci_checks, "no check steps in ci.yml's test job -- parser broken"
    declared_steps = [p.strip() for p in declared("Test").split("&&")]

    # direction 1: the declaration runs in CI, in order, with identical args
    pos = 0
    for d in declared_steps:
        while pos < len(ci_checks) and ci_checks[pos] != d:
            pos += 1
        assert pos < len(ci_checks), (
            f"declared `{d}` does not appear in ci.yml's test job in order: "
            f"{ci_checks}"
        )
        pos += 1

    # direction 2: every CI check is declared or pinned CI-only (with reason)
    for p in ci_checks:
        if p in declared_steps:
            continue
        assert p in CI_ONLY_TEST_STEPS, (
            f"ci.yml check `{p}` is neither in the declared Test command nor "
            "pinned in CI_ONLY_TEST_STEPS with a reason -- extend the "
            "declaration or record why it is CI-side; the mirror must not "
            "silently diverge from CI"
        )

    # direction 3: pins stay fresh -- a pin CI stopped running is a dead excuse
    stale = CI_ONLY_TEST_STEPS - set(ci_checks)
    assert not stale, (
        f"CI_ONLY_TEST_STEPS pins steps ci.yml no longer runs: {stale} -- "
        "update the pin or the declaration; never leave a dead excuse"
    )


# ── the parser's completeness is itself a fact ──────────────────────────────

SYNTHETIC_WF = """\
name: synthetic
on: push
jobs:
  probe:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - name: a named step
        run: echo named
      - run: |
          echo block-one
          echo block-two && echo block-three
      - run: echo inline
      - run: >
          echo folded
"""


def test_ci_run_parser_sees_every_step_shape():
    """An equality check on an under-read workflow is a check that cannot see
    the drift it exists for: `- run: <one line>` alone misses named steps and
    block scalars, and `assert invocations` only fires when ZERO steps match."""
    assert ci_run_values(SYNTHETIC_WF) == [
        "echo named",
        "echo block-one\necho block-two && echo block-three",
        "echo inline",
        "echo folded",
    ]
    # Counted BY job, not hard-coded: a literal total step count goes stale on
    # the PR that adds a step (this file's history: 4 -> 5 at #134 -> 7) and the
    # equality then stops being the guard it looks like. Every job in the
    # workflow is listed, so a job whose steps go unasserted is itself a failure
    # -- that is what "no step is invisible" means in practice. Jobs are read
    # from under the `jobs:` key (a bare `^  name:$` scan also catches `on:`'
    # children like `push:`).
    jobs_block = ci_workflow().split("\njobs:\n", 1)[1]
    jobs = [m.group(1) for m in
            re.finditer(r"^  ([a-z][a-z-]*):$", jobs_block, re.MULTILINE)]
    assert jobs == ["lint", "test", "floor-band"], jobs
    per_job = {job: len(ci_run_values(ci_job_lines(ci_workflow(), job)))
               for job in jobs}
    assert per_job == {"lint": 4, "test": 4, "floor-band": 2}, per_job
    assert len(ci_run_values(ci_workflow())) == sum(per_job.values()), (
        "a run step lives outside the listed jobs: the per-job counts above "
        "silently under-read the workflow"
    )


# ── the coverage floor: value, measurement, freshness wiring ───────────────

# The slack unit (#134) has ONE home: scripts/check_coverage_slack.py. The
# tests import it rather than restating a number, because a tolerance written
# twice is the first thing to drift -- the floor test below uses it to decide
# how far the measurement line may sit from the floor literal, and a re-typed
# 0.05 there would eventually disagree with the CI step it mirrors.
sys.path.insert(0, str(REPO / "scripts"))
import check_coverage_slack as checker  # noqa: E402 -- needs the path insert

def one_statement_pt(stmts: int) -> float:
    """The script's unit, re-derived for a given denominator (same formula
    the script uses: 100 / num_statements)."""
    return 100.0 / stmts


# ── the rationale's home: below the managed block ───────────────────────────

# One token per load-bearing fact, as written in AGENTS.md's hygiene note.
RATIONALE_FACTS = (
    "ADR-0001",  # serve/ + iron/ frozen to the F subset
    "#108",      # scripts/ gets the full rule set
    "#104",      # the coverage floor is CI-side
    "#111",      # why no local build: importable residue faked a version check
    "#106",      # dynamic version facts (CI's pip install . provides them)
    "#97",       # py.typed packaging facts (same)
)

def test_the_floor_has_one_value_and_one_measurement_across_every_home():
    """The floor is ONE fact with FOUR homes: ci.yml's step (the check CI
    runs), the CI_ONLY_TEST_STEPS pin (pinned by exact string, asserted in
    both directions against ci.yml's step),
    ci.yml's `TOTAL is now N % (covered of total stmts)` line, and AGENTS.md's
    rationale. The two prose homes are not enforced by CI, so they are CHECKED
    here rather than deleted: an unenforced restatement is declaration drift --
    a PR that bumps the step and forgets the prose leaves a comment that
    misdescribes the gate it documents, the failure this repo keeps catching
    in its guards. ci.yml's own comment tells the next person to DERIVE the
    floor from the counts, so the counts on that line are checked against the
    literal too. Deliberately NOT scanned: the block's rule EXAMPLES (a
    `90.70` floor, a `90.65` total, `90.6499`) and its HISTORY numbers (65 %,
    109 of 229, 234 of 1706) -- those are rules and history, not the live
    value, and a gate that cries wolf on correct text gets ignored."""
    # The step runs through a shell, so the flag reaches argparse in three
    # shapes: `--cov-fail-under=V`, `--cov-fail-under V`, and a quoted value
    # (the shell strips the quotes -- pytest-cov's own validate_fail_under
    # would REJECT a literal `"90.06"`, so the quoting is shell-level, not
    # argparse's). A stale mention written in any of those shapes is still a
    # live floor somewhere, so the pattern admits all three rather than only
    # the one ci.yml happens to use today (the first version missed the
    # quoted/space forms).
    step_pat = re.compile(r"--cov-fail-under\s*=?\s*\"?([0-9]{2}\.[0-9]{1,2})\"?")
    meas_pat = re.compile(
        r"TOTAL is now ([0-9]{2}\.[0-9]{1,2})\s*% \((\d+) of (\d+) stmts\)"
    )
    # coverage reads `fail_under` from pyproject.toml, .coveragerc[.toml],
    # setup.cfg and tox.ini; pytest-cov adopts it whenever the CLI flag is
    # absent, and a quoted or 3-decimal value is equally live, so both shapes
    # are scanned.
    # Two shapes are deliberately NOT scanned:
    #   `fail_under = 90` (an integer) cannot be compared to this test's
    # two-decimal literal without re-deriving coverage's rounding, and coverage
    # parses it as 90.0 -- a floor far below any live value, so it cannot be a
    # stale-duplicate home; it is a loosened gate, which #134's slack detector
    # owns.
    #   a trailing inline comment (`fail_under = 90.06  # sync`) is missed by
    #   the `\s*$` anchor. Catching it needs a parser that knows which section
    #   the key sits in -- an unanchored scan would fire on the prose examples
    #   this test deliberately tolerates (AGENTS.md quotes the flag shape on
    #   purpose). Filed on #134, whose slack detector is the other half of
    #   keeping the floor fresh.
    cfg_pat = re.compile(r"^\s*fail_under\s*=\s*\"?([0-9]{2}\.[0-9]+)\"?\s*$")
    # precision <= the floor's own decimal count is DISPLAY-ONLY: _fail_under_
    # precision is max(precision, literal decimals), so it cannot change the
    # comparison and is allowed. Anything HIGHER re-decides the gate's precision
    # and changes what the TOTAL row prints (the ci.yml comment documents the
    # default), so it is rejected. Anchored to a bare key line, like the others.
    prec_pat = re.compile(r"^\s*precision\s*=\s*\"?([0-9]+)\"?\s*$")

    steps = [
        s for s in ci_run_values(ci_job_lines(ci_workflow(), "test"))
        if "--cov-fail-under" in s
    ]
    assert steps, (
        "ci.yml's test job has no --cov-fail-under step: the coverage ratchet "
        "is gone (checks shift, never vanish) and this guard is vacuous"
    )
    ci_step = steps[0]
    m = re.search(r"--cov-fail-under\s*=?\s*\"?([0-9][0-9.]*)\"?", ci_step)
    assert m, (
        f"ci.yml's ratchet step has no parsable floor value: {ci_step!r}; "
        "if the flag changed shape, update the step FIRST and this pattern with "
        "it (the check moves its own value, it is never removed)"
    )
    live = m.group(1)
    decimals = len(live.split(".")[1]) if "." in live else 0
    assert not live.endswith("0"), (
        f"ci.yml's floor `{live}` ends in a trailing zero: coverage derives the "
        f"comparison precision from the literal's own decimal places, so float "
        f"(\"90.70\") is 90.7 and the gate silently drops to ONE decimal (a 90.65 "
        f"total passes it). Write the highest value whose last digit is not 0."
    )
    homes, measurements, cfgs = [], [], []
    precs = []
    scanned = sorted((REPO / ".github/workflows").rglob("*")) + [
        REPO / name for name in
        ("AGENTS.md", "pyproject.toml", ".coveragerc", ".coveragerc.toml",
         "setup.cfg", "tox.ini")
    ]
    for f in scanned:
        if not f.is_file():
            continue
        # suffix-gated so the scan cannot sweep unrelated text files in
        # .github/workflows; the dot/INI config names carry no usable suffix.
        if (f.suffix not in (".yml", ".yaml", ".md", ".toml")
                and f.name not in (".coveragerc", "setup.cfg", "tox.ini")):
            continue
        for n, line in enumerate(f.read_text().splitlines(), 1):
            for mm in step_pat.finditer(line):
                homes.append((str(f.relative_to(REPO)), n, mm.group(1)))
            for mm in meas_pat.finditer(line):
                measurements.append((str(f.relative_to(REPO)), n,
                                     mm.group(1), int(mm.group(2)),
                                     int(mm.group(3))))
            for mm in cfg_pat.finditer(line):
                cfgs.append((str(f.relative_to(REPO)), n, mm.group(1)))
            for mm in prec_pat.finditer(line):
                precs.append((str(f.relative_to(REPO)), n, mm.group(1)))

    wrong = [h for h in homes if h[2] != live]
    assert not wrong, (
        f"stale coverage-floor prose: {wrong} disagree with ci.yml's step "
        f"value {live}; update the sentence or delete the number"
    )
    # Presence is pinned PER FILE, not by a match count: an extra mention inside
    # ci.yml must never stand in for AGENTS.md's home (the first version of
    # this test counted matches and passed on exactly that swap).
    for required in ("AGENTS.md", ".github/workflows/ci.yml"):
        assert any(h[0] == required for h in homes), (
            f"no `--cov-fail-under=<value>` home found in {required}: either "
            "its shape drifted out of the pattern or the prose home disappeared "
            "and this guard went vacuous -- mutation-probe it if you removed one"
        )
    assert len(measurements) == 1, (
        f"expected exactly one 'TOTAL is now N % (A of B stmts)' line, found "
        f"{measurements}: either the measurement home is gone (the guard is "
        "now vacuous) or two places claim the live number (two homes for one "
        "fact)"
    )
    (path, lineno, meas_value, covered, stmts) = measurements[0]
    assert stmts > covered > 0, (
        f"implausible counts ({covered} of {stmts}) at {path}:{lineno}"
    )
    # The counts must derive to the value the line STATES (line self-consistency;
    # coverage's own formula, results.py:340 is `(100.0 * n) / d`, so the
    # derive cannot disagree with the tool at an exact .xx5 tie).
    meas_decimals = len(meas_value.split(".")[1]) if "." in meas_value else 0
    derived = round((100.0 * covered) / stmts, meas_decimals)
    assert derived == float(meas_value), (
        f"{path}:{lineno} counts ({covered} of {stmts}) derive to {derived}, "
        f"not the measurement the line states ({meas_value}); ci.yml's comment "
        "sends the next person to compute the floor FROM these counts, so a "
        "stale count pair leads them to the wrong number"
    )
    # Floor vs measurement: the FRESHNESS half (#134), run through the SCRIPT's
    # own comparison rather than re-derived here -- the slack unit has one home
    # in scripts/check_coverage_slack.py, and a tolerance typed twice is the
    # first thing to drift. Before #134 this test asserted `meas_value == live`
    # exactly, which made the prose and the gate agree on a number that was
    # itself 0.16 pt under the measurement -- agreement is not freshness. Now:
    # the floor may sit AT or one statement under the measurement, and NOT
    # above it (that direction the step's own gate already enforces).
    ok, msg = checker.check(
        ci_workflow(),
        {
            "num_statements": stmts,
            "missing_lines": stmts - covered,
            "percent_covered": (100.0 * covered) / stmts,
        },
    )
    assert ok, (
        f"ci.yml's floor literal and its own measurement line fail #134's "
        f"slack check: {msg}"
    )
    # The DERIVATION, not just the band: the literal must be the raw quotient
    # TRUNCATED to two decimals (never rounded -- a rounded-up literal exits 0
    # because `should_fail_under` compares the ROUNDED total, yet prints
    # `not reached` in the same step, mechanic (c)), stepped down 0.01 once when
    # the truncated value ends in a trailing zero (mechanic (b): float("90.90")
    # is 90.9 and silently gates at ONE decimal). Measured on this repo's 1717-
    # of-1880 total: 91.32978 truncates to 91.32 (no trailing zero, kept); a
    # `91.33` literal exits 0 AND prints FAIL. Enforcing the formula here is
    # what stops the floor from creeping into the rounding band on a re-measure
    # PR that only re-types a number.
    raw = (100.0 * covered) / stmts
    truncated = int(raw * 100) / 100.0
    expected = truncated - 0.01 if f"{truncated:.2f}".endswith("0") else truncated
    assert abs(float(live) - round(expected, 2)) < 1e-9, (
        f"ci.yml's floor {live} is not the measurement's truncation: {covered} "
        f"of {stmts} stmts = {raw:.5f} truncates to {truncated:.2f}"
        + (" and steps down to "
           f"{truncated - 0.01:.2f} (trailing zero)" if f"{truncated:.2f}".endswith("0")
           else "")
        + f", i.e. {expected:.2f}. Rounding up instead puts the literal ABOVE "
        "the raw total, where the gate passes on the rounded compare while the "
        "banner prints `not reached` -- a FAIL line in a GREEN job."
    )
    # The step must actually RUN the slack check, not just carry the floor:
    # the whole point of #134 is that the freshness half lives in CI, and a
    # step that quietly drops the chained call loosens the ratchet invisibly
    # (checks shift, never vanish).
    slack_calls = [
        s for s in ci_run_values(ci_job_lines(ci_workflow(), "test"))
        if "check_coverage_slack" in s
    ]
    assert slack_calls, (
        "ci.yml's test job no longer runs scripts/check_coverage_slack.py: the "
        "floor's freshness half is gone, and every stale-low floor this repo "
        "has ever shipped (65 / 79 / 90.06) would pass CI green again"
    )
    assert not cfgs, (
        f"a SECOND enforcement home appeared: {cfgs}. pytest-cov adopts a "
        "config-file `fail_under` whenever the CLI flag is absent, so a config "
        "floor competes invisibly with ci.yml's step; keep the check in ci.yml."
    )
    for p in precs:
        assert int(p[2]) <= decimals, (
            f"coverage `precision` at {p[0]}:{p[1]} is {p[2]}, above the floor "
            f"literal's {decimals} decimal places: pytest-cov feeds it into "
            "_fail_under_precision as max(precision, literal decimals), so it "
            "re-decides the comparison precision of the floor AND changes what "
            "the TOTAL row prints (the ci.yml comment documents the default). "
            "Keep the floor's semantics in the literal."
        )


def test_project_rationale_lives_outside_the_managed_block():
    """adopt replaces EVERYTHING between the BEGIN/END markers with the skill
    template (measured: scripts/adopt.sh case 2 splices the whole rendered
    template in), preserving only the backticked command values. Rationale
    written on the in-block declaration lines is therefore deleted by the
    next re-adopt. The why lives below the END marker -- one home, where
    re-adopt cannot reach -- and this test pins it there."""
    text = (REPO / "AGENTS.md").read_text()
    begin = text.index("<!-- BEGIN dev-workflow")
    end = text.index("<!-- END dev-workflow -->")
    managed, own = text[begin:end], text[end:]
    for fact in RATIONALE_FACTS:
        assert fact not in managed, (
            f"{fact} rationale sits inside the dev-workflow managed block; "
            "the next re-adopt silently deletes it -- move it below the "
            "END marker (Platform hygiene)"
        )
        assert fact in own, (
            f"{fact} rationale has no home below the managed block -- it is "
            "neither in the block (wiped by re-adopt) nor anywhere else. "
            "One fact, one home."
        )


# ── ruff lint config ─────────────────────────────────────────────────────

# Every rule CODE a test in tests/ cites must be covered by pyproject's
# `[tool.ruff.lint] select`, using ruff's own semantics: an entry covers itself
# and every code it strings-prefixes, so `PTH` covers `PTH118` while `S110`
# covers only `S110`. Derived from the tests, not copied from the config: a
# duplicated list here would be a second home that drifts on the next PR.
_RULE_CODE = re.compile(r"\b(S\d{3}|SIM\d{3}|BLE\d{3}|PTH\d{2,3}|RUF\d{3}|B\d{3})\b")


def test_every_rule_code_named_by_a_test_is_selected_by_ruff():
    """#129's guard, generalised. Each of #96's lint stages left a regression
    lock in tests/ that names the rule it locks (S110/S112/SIM105 in
    test_detect.py, S607 across test_embed / test_runner_enable /
    test_subprocess_timeouts, PTH in test_marker_protocol). The lock is only
    worth having while CI actually runs the rule it names, and nothing said
    so: measured, deleting `S110` from select left the suite at 448 passed
    -- #121's lock silently became prose about a rule nothing enforces.

    RUF100 is asserted separately because it is the one selected code no test
    names in its body: its guard is the `# noqa` directives themselves, and
    inline `# noqa: PTHxxx -- <reason>` leaves are the single enforced home
    for the unsuitable PTH sites (#127), so 12+ directives depend on it
    staying on -- the stale `# noqa: F401` it flagged on the day it was
    enabled is the worked example (#129). tomllib is stdlib 3.11+, so this
    skips BELOW the declared 3.9 floor with a stated reason, matching
    test_packaging's metadata guards."""
    tomllib = pytest.importorskip(
        "tomllib",
        reason="pyproject is TOML; tomllib is stdlib 3.11+ and the declared "
        "floor (3.9) is below that -- same skip as test_packaging's metadata "
        "guards, so a 3.9/3.10 interpreter skips with the reason stated "
        "instead of erroring at import",
    )
    lint_cfg = tomllib.loads(
        (REPO / "pyproject.toml").read_text(encoding="utf-8")
    )["tool"]["ruff"]["lint"]
    select = lint_cfg["select"]
    assert select, "empty ruff select: every lint lock in tests/ is inert"

    # This guard's own file is EXCLUDED: its docstring cites the very codes
    # it scans for, so including it made `assert cited` unable to ever fire
    # -- measured: stripping every citation from all OTHER test files left
    # the guard GREEN (the twelfth instance of "a guard that passes on the
    # drift it exists to catch"). A guard cannot be its own evidence.
    cited = {}
    own = Path(__file__).name
    for f in sorted(p for p in (REPO / "tests").glob("*.py") if p.name != own):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            for m in _RULE_CODE.finditer(line):
                cited.setdefault(m.group(1), f"{f.name}:{n}")
    assert cited, (
        "no rule code is cited anywhere in tests/: this guard went vacuous -- "
        "if #96's regression locks were deleted, this guard must go with them"
    )

    def covered(code: str) -> bool:
        return any(code == sel or code.startswith(sel) for sel in select)

    uncovered = {c: where for c, where in cited.items() if not covered(c)}
    assert not uncovered, (
        f"tests/ cite rule codes {sorted(uncovered)} that ruff does not select "
        f"(select={sorted(select)}); their regression locks describe rules CI "
        "never runs. First citation per code: "
        + "; ".join(f"{c} at {uncovered[c]}" for c in sorted(uncovered))
        + " -- put the code (or its category) back in select, or delete those "
        "locks AND this guard, deliberately."
    )
    # A bare CATEGORY in per-file-ignores switches off every code under it,
    # including the trap codes tests/ itself pins (PTH100/119/120/207), so an
    # ignore that names codes is the enforceable shape. Measured drift:
    # `"tests/*" = ["PTH"]` silences 4 enforced codes with no finding anywhere.
    ignores = lint_cfg.get("per-file-ignores", {})
    bare = {k: v for k, v in ignores.items()
            if any(len(code) <= 3 for code in v)}
    assert not bare, (
        f"per-file-ignores {bare} suppresses whole rule CATEGORIES: every code "
        f"under them goes unenforced in those files, including codes tests/ "
        f"itself pins. Name the specific codes that are fixture shapes and "
        f"leave the rest enforced -- deliberate act, never a config cleanup. "
        f"Current entries: {sorted(ignores.items())}"
    )
    assert "RUF100" in select, (
        "RUF100 is not selected: an obsolete `# noqa` directive then rots "
        "silently, and inline `# noqa: PTHxxx -- <reason>` leaves are the "
        "single enforced home for the unsuitable PTH sites (#127), so 12+ "
        "directives depend on this rule staying on."
    )


def test_the_floor_band_job_runs_PYPROJECTS_FLOOR_NOT_A_GUESSED_ONE():
    """#138: the runtime half of the floor claim lives in ci.yml's `floor-band`
    job -- the test job runs 3.12, so "the suite COLLECTS at the declared floor"
    is only verifiable where a floor interpreter actually starts. The job must
    not hardcode `3.9`: #94's rule is one home per fact, and the floor's home is
    pyproject's `requires-python`, so the step READS it. This test proves the
    READ works -- it RUNS the step's own grep against the real pyproject.toml
    and compares with the parsed floor -- because a grep that silently matches
    NOTHING yields an EMPTY version, and `uv venv --python ""` is the kind of
    failure that reads like an environment glitch, not a broken pin (#138's
    own root cause was prose+config agreeing on a floor that was never RUN)."""
    job = ci_job_lines(ci_workflow(), "floor-band")
    steps = ci_run_values(job)
    assert len(steps) == 2, steps  # uv provisioning + the floor run step
    run = "\n".join(steps)
    literals = re.findall(r"--python\s+['\"]?3\.\d+", run)
    assert not literals, (
        f"floor-band hardcodes an interpreter ({literals}): the floor's home is "
        f"pyproject requires-python; re-read this pin if the floor moves"
    )

    m = re.search(
        r"grep -oP '(?P<pat>\^[^\n]*requires-python[^\n]*)' pyproject\.toml", run
    )
    assert m, (
        "no grep extracting `requires-python` from pyproject.toml in the "
        f"floor-band step: the interpreter is no longer tied to the declared "
        f"floor:\n{run}"
    )
    # RUN the step's grep against the real file -- a grep matching nothing is
    # how this whole class of pin dies silently (empty version, odd error).
    grep = shutil.which("grep")
    assert grep, "no grep on PATH: this guard cannot run the step's read"
    proc = subprocess.run(
        [grep, "-oP", m.group("pat"), "pyproject.toml"],
        cwd=str(REPO), capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, (
        f"the floor-band step's grep finds nothing in pyproject.toml "
        f"(rc={proc.returncode}): floor=$(empty) -- fix the grep, "
        "not the pyproject"
    )
    from test_packaging import _declared_floor_str  # one home for the read

    assert proc.stdout.strip() == _declared_floor_str().lstrip(">="), (
        f"floor-band grep yields {proc.stdout.strip()!r} but pyproject's "
        f"requires-python is {_declared_floor_str()!r} -- the job runs a "
        "different interpreter than the declared floor"
    )
    # the job must RUN the suite, not only collect it: collection catches
    # import-time PEP 604 breakage, but #115/#138's class of defect is a
    # CLAIM that is never executed at all -- `--collect-only` is that half.
    # The floor venv's interpreter, invoked as `-m pytest tests` (NOT the bare
    # console script, NOT --collect-only): #111's mechanism -- the -m form from
    # the checkout root is what puts the working tree ahead of the installed
    # copy, so the floor run exercises THIS tree the same way the 3.12 job does.
    assert re.search(r"python\"?\s+-m pytest -q tests\b(?!\s*--collect-only)", run), (
        "floor-band does not run the full suite with `python -m pytest -q tests` "
        "on the floor interpreter (a bare `pytest`, or --collect-only, is not the "
        "suite and not the #111 invocation shape)"
    )
