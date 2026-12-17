#!/usr/bin/env python3
"""#134: the coverage floor's FRESHNESS half.

`--cov-fail-under` answers one question -- did coverage fall BELOW the floor.
It can never answer the other: has coverage RISEN ABOVE it. coverage's
`should_fail_under` is `round(total, precision) < fail_under`, so raising the
total can never fail the gate, and headroom accumulates invisibly until someone
happens to re-measure. That is not hypothetical here: the floor sat at `65`
against a 1706-statement suite (deleting ALL of tests/test_cli.py, 13.7 %,
still passed -- 14.3 pt of slack), at `79` 2.4 pt under its own tree (#119),
and at `90.06` when the tree measured `90.69` (#127 green with 0.63 pt), which
is why #124 had to exist at all. #124 fixed the prose/consistency half of the
floor and left this freshness half open.

So this script enforces the SECOND half of the same fact, in the SAME step.
It reads the floor from the ONE home that value has -- ci.yml's
`--cov-fail-under=` literal -- and the measurement from the coverage data the
same job just produced, then fails when the floor sits MORE THAN ONE STATEMENT
below the measurement. A statement (`100 / num_statements` pt) is the unit
rather than a fixed epsilon: at 1880 statements it is 0.0532 pt, and the unit
tracks the denominator automatically as the denominator moves.

The tolerance and the comparison live HERE, once; the floor-consistency test
imports them rather than re-deriving them, so the two cannot disagree about
what "fresh" means.

Usage -- run in the job's working directory AFTER the coverage step wrote its
data (the chain below shows how CI does it):

    python -m coverage json -o cov.json -q && python scripts/check_coverage_slack.py

Exit 1 means: raise the floor literal in ci.yml (and its prose home, and
AGENTS.md's) to the highest value at most the measurement that does NOT end in a
trailing zero -- `float("90.90")` is `90.9`, which silently gates at ONE decimal
(see ci.yml's mechanic (b)).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# The floor's single enforcement home, as a regex over the workflow text: the
# `=` form and the space form both reach argparse through the shell, and a
# quoted value is equally a live floor (the shell strips the quotes; pytest-cov
# would reject a literal `"90.06"`).
FLOOR_RE = re.compile(r"--cov-fail-under\s*=?\s*\"?([0-9]{2}\.[0-9]{1,2})\"?")
DEFAULT_WORKFLOW = Path(".github/workflows/ci.yml")


def check(workflow_text: str, totals: dict) -> tuple[bool, str]:
    """The whole fact, in one place.

    Reads the floor out of the workflow text (`--cov-fail-under=<value>` /
    `--cov-fail-under <value>`, quoted or bare -- the shell strips quotes, so
    all three reach argparse the same way) and the measurement out of coverage's
    `totals`, then reports `(ok, message)`. Raises ValueError when the floor
    home is missing or ambiguous: a slack check that silently PICKS one of two
    disagreeing literals is the very failure mode it exists to catch, so the
    caller decides -- CI fails the step, the test fails the suite.
    """
    found = FLOOR_RE.findall(workflow_text)
    if not found:
        raise ValueError(
            "no `--cov-fail-under=<value>` in the workflow text: the floor's "
            "single home is gone, so this check cannot say whether it is fresh"
        )
    distinct = sorted(set(found))
    if len(distinct) > 1:
        raise ValueError(
            f"{len(distinct)} different floor literals {distinct} in the "
            "workflow: one fact, one home -- a second literal means one of "
            "them is stale prose wearing a command's clothes"
        )
    floor = float(found[0])

    stmts, missing = totals["num_statements"], totals["missing_lines"]
    covered = stmts - missing
    measured = totals["percent_covered"]
    if not (stmts > 0 and 0 <= missing <= stmts):
        raise ValueError(f"implausible coverage totals: {totals!r}")

    one_statement = 100.0 / stmts
    slack = measured - floor
    counts = f"({covered} of {stmts} stmts)"
    if slack > one_statement:
        return False, (
            f"coverage floor is STALE: measured {measured:.2f}% {counts} but "
            f"the step runs --cov-fail-under={floor} -- {slack:.2f} pt of "
            f"headroom, more than one statement ({one_statement:.4f} pt). "
            "A ratchet with this much headroom bites nothing: at floor 65 "
            "deleting a 13.7% test file still passed (#104 review finding 4). "
            "Raise the floor literal to the highest value at most the "
            "measurement that does NOT end in a trailing zero "
            "(float('90.90') is 90.9, which silently gates at ONE decimal -- "
            "ci.yml's mechanic (b)) and re-run the local mirror."
        )
    if slack < 0:
        return False, (
            f"measurement {measured:.2f}% is BELOW the floor {floor}: the "
            f"--cov-fail-under gate should have failed the run first -- the "
            f"two comparators disagree, check `precision` (ci.yml's mechanic "
            f"(a)/(c))"
        )
    return True, (
        f"floor {floor} is within one statement ({one_statement:.4f} pt) of "
        f"the measurement {measured:.2f}% {counts}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", default="cov.json",
                    help="coverage JSON report (written by `coverage json`)")
    ap.add_argument("--workflow", default=str(DEFAULT_WORKFLOW),
                    help="the file carrying the floor literal")
    args = ap.parse_args(argv)

    try:
        totals = json.loads(Path(args.json).read_text(encoding="utf-8"))["totals"]
    except FileNotFoundError:
        print(f"ERROR: {args.json} not found: run the coverage step with "
              "`--cov-report=json:<path>` first (see this script's docstring)",
              file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"ERROR: {args.json} is not valid JSON: {exc}", file=sys.stderr)
        return 1
    try:
        ok, msg = check(Path(args.workflow).read_text(encoding="utf-8"), totals)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(("FAIL " if not ok else "OK ") + msg)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
