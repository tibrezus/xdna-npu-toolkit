"""AGENTS.md's declared commands are the local CI mirror (gate 9).

`#113`: the Test command was filled in, but Lint and Build were still the
adopt template's placeholder text, so the preflight had nothing to run for
lint and the local mirror silently covered only tests. The consequence of an
undclared mirror is that lint breakage is discovered in CI -- exactly what
Local-first forbids -- and nobody records which ruff invocation is the
project's.

So the declaration is checked the same way CONTEXT.md's citations are (#100):
drift in the prose that is supposed to keep the system honest is a failure,
not a preference.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def declared(label: str) -> str:
    """the backticked command after `- **<label> command:**` in AGENTS.md"""
    text = (REPO / "AGENTS.md").read_text()
    m = re.search(
        rf"^- \*\*{label} command:\*\* (.*)$", text, flags=re.M
    )
    assert m, f"AGENTS.md has no `- **{label} command:**` line"
    return m.group(1).strip().strip("`")


def test_lint_and_build_commands_are_declared_not_placeholders():
    for label in ("Lint", "Build", "Test"):
        value = declared(label)
        assert not value.startswith("("), (
            f"{label} command is still adopt's placeholder text: {value!r} -- "
            "an undeclared mirror means lint/build breakage is found in CI, "
            "which the Local-first rule forbids (#113)"
        )
        assert value != "none", f"{label} command declared 'none'"


def test_declared_lint_covers_every_ruff_invocation_ci_runs():
    """The declaration and CI must not be able to disagree.

    Every `ruff ...` argument list in the workflow must appear in the declared
    lint command, so a future CI step that widens the scope (scripts/ under
    #108 is the precedent) forces the declaration to follow. This is the
    one-home rule: "the lint scope" is one fact, declared once and mirrored.
    """
    wf = (REPO / ".github" / "workflows" / "ci.yml").read_text()
    declared_lint = declared("Lint")
    invocations = set()
    for step in re.findall(r"- run: (.*)", wf):
        for part in step.split("&&"):
            part = part.strip()
            if "ruff check" in part:
                # strip the `pip install ruff &&` prefix on the first step
                ruff = part[part.index("ruff check"):]
                invocations.add(ruff)
    assert invocations, "no ruff step found in ci.yml -- the parser is broken"
    missing = [i for i in invocations if i not in declared_lint]
    assert not missing, (
        "ci.yml lints scopes the declared Lint command does not cover: "
        + "; ".join(missing)
    )


def test_declared_lint_respects_the_frozen_boundary():
    """ADR-0001: serve/ and iron/ are frozen measurement records, so CI lints
    them with the bug-catching subset only. A style sweep there churns proven
    benchmark scripts with no behavioural gain, and it is a policy, so it is
    pinned."""
    lint = declared("Lint")
    for frozen in ("serve", "iron"):
        pat = rf"--select\s+\S*\bF\b\S*[^&|;]*.*\b{frozen}\b|{frozen}\b[^&|;]*--select\s+\S*\bF\b"
        step = [s for s in lint.split("&&") if re.search(rf"\b{frozen}\b", s)]
        assert step, f"{frozen} missing from the declared lint command entirely"
        assert "--select" in step[0], (
            f"{frozen} must be linted with an explicit narrow rule set "
            f"(ADR-0001), got: {step[0]}"
        )
        assert "--select F" in step[0], step[0]


def test_build_command_names_a_real_builder():
    build = declared("Build")
    assert re.search(r"\b(uv build|python -m build)\b", build), build
