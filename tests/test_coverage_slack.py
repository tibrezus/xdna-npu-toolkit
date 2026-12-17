"""The floor's FRESHNESS half (#134).

`--cov-fail-under` fails when coverage falls BELOW the floor. It can never
fail when coverage RISES above it: coverage's `should_fail_under` is
`round(total, precision) < fail_under`. So every past instance of a stale-low
floor was CI-green: floor `65` left 14.3 points of slack (deleting all of
tests/test_cli.py, 234 of 1706 stmts, still passed -- #104 review finding 4),
`79` sat 2.4 pt under its own tree (#119), and #127 landed with the floor at
`90.06` against a `90.69` measurement, which is what forced #124. #124 made
the homes AGREE on the value; only this check makes the value FRESH.

Unit home for scripts/check_coverage_slack.py, mirroring how tests/test_doc_citations.py
is the unit home for scripts/check_doc_citations.py: the CI step calls the
script, the suite proves the script bites.
"""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "check_coverage_slack.py"

sys.path.insert(0, str(ROOT / "scripts"))
import check_coverage_slack as checker  # noqa: E402 -- needs the path insert above

STEP = "python -m pytest -q --cov=engine --cov-report=term --cov-fail-under={floor} tests"


def totals_of(covered: int, stmts: int) -> dict:
    """coverage's own arithmetic for the measurement (results.py:340 is
    `(100.0 * n) / d`), so the fixtures cannot disagree with the tool."""
    return {
        "num_statements": stmts,
        "missing_lines": stmts - covered,
        "percent_covered": (100.0 * covered) / stmts,
    }


def wf_text(floor: str) -> str:
    return f"      - run: {STEP.format(floor=floor)}\n"


def run_checker(*args: str) -> subprocess.CompletedProcess:
    """Always from the repo root with ABSOLUTE paths, as test_doc_citations.py
    does: a CWD-relative invocation made the check fail whenever pytest ran
    from elsewhere (that file's review finding 6)."""
    return subprocess.run(
        [sys.executable, str(CHECKER), *args],
        capture_output=True,
        text=True,
        timeout=180,
        cwd=ROOT,
    )


def write_cov(tmp_path: Path, totals: dict, name: str = "cov.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps({"totals": totals}), encoding="utf-8")
    return path


# ── the comparison itself ──────────────────────────────────────────────────


def test_slack_above_one_statement_fails():
    """The headline: 0.16 pt of headroom at this repo's 1880-statement
    denominator is 3 statements, more than the unit, so it must go RED. This
    is the real drift #132 introduced (measurement 90.90, floor 90.74) that
    CI would have accepted."""

    ok, msg = checker.check(wf_text("90.74"), totals_of(1709, 1880))
    assert not ok, msg
    assert "STALE" in msg and "90.9" in msg and "0.16" in msg


def test_floor_at_the_measurement_is_fresh():

    ok, msg = checker.check(wf_text("90.9"), totals_of(1709, 1880))
    assert ok, msg


def test_floor_one_statement_below_the_measurement_is_fresh():
    """The unit, from BOTH ends of the boundary: 100/1880 = 0.05319 pt, and a
    floor 0.05 below the measurement is the last value that is fresh. Pinning
    the boundary matters because the whole design argument is that a floor
    WITHIN one statement is not stale -- get it wrong by a hair and every
    re-measure PR goes RED, which is the 'cries wolf' failure mode."""

    # Arithmetic EXACT to the decimal place, so the boundary cannot be blurred
    # by rounding: at 1000 statements one statement is 0.1 pt. 908/1000 = 90.8
    # exactly, so floor 90.7 leaves slack 0.1 = the unit and must pass, while
    # 90.69 leaves 0.11 and must not. The same pair at this repo's real
    # 1880-statement denominator is NOT representable at two decimals (90.85
    # would imply slack 0.0543 > the unit 0.0532), which is why the fixture
    # moves the denominator instead of the tolerance.
    ok, _ = checker.check(wf_text("90.7"), totals_of(908, 1000))
    assert ok, "slack == the unit must pass"
    ok2, _ = checker.check(wf_text("90.69"), totals_of(908, 1000))
    assert not ok2, "slack just over the unit must go RED"


def test_the_unit_tracks_the_denominator():
    """Not a fixed epsilon: at a 500-statement denominator one statement is
    0.2 pt, so a 0.1 pt gap that is stale at 1880 is fresh at 500. A hard-coded
    0.05 would go red on correct data the day the tree shrinks."""

    small = totals_of(454, 500)  # 90.8 %
    ok, _ = checker.check(wf_text("90.7"), small)
    assert ok, "0.1 pt = half a statement at 500 stmts: fresh"
    big = totals_of(1709, 1880)  # 90.904 %
    ok2, _ = checker.check(wf_text("90.85"), big)
    assert not ok2, "the same 0.05 pt is under one statement, 0.054 -- RED"


def test_floor_above_the_raw_measurement_fails():
    """The literal must sit AT or BELOW the raw quotient, and the way to derive
    it is TRUNCATION -- never rounding up. Measured on THIS repo's own total
    (1717 of 1880 = 91.32978 %): a `91.33` literal EXITS 0 because coverage's
    `should_fail_under` compares the ROUNDED total, yet the same step's banner
    prints `not reached` -- a FAIL line inside a GREEN job, which the next
    reader 'fixes' by loosening a step that was passing. Tolerating the rounding
    band here would be a gate that cries wolf on the log it prints."""

    ok, msg = checker.check(wf_text("91.33"), totals_of(1717, 1880))
    assert not ok, msg
    assert "ABOVE the raw measurement" in msg and "TRUNCATION" in msg
    # the truncated literal is what the step must run, and it is fresh
    ok2, msg2 = checker.check(wf_text("91.32"), totals_of(1717, 1880))
    assert ok2, msg2


def test_a_whole_point_below_the_measurement_fails():
    """The old below-floor branch: a measurement a full point under the floor
    cannot coexist with a passing `--cov-fail-under`, so reaching here means
    the two comparators diverged (a configured `precision`, mechanic (a))."""

    ok, msg = checker.check(wf_text("90.89"), totals_of(1700, 1880))
    assert not ok and ("BELOW the floor" in msg or "ABOVE the raw" in msg)


def test_ambiguous_floor_home_fails_closed():
    """Two different literals in the workflow: a slack check that PICKS one
    silently certifies a fact it did not verify. Same fail-closed shape as the
    floor test's `len(set(...)) > 1` guard."""

    text = wf_text("90.89") + "\n# history: --cov-fail-under=90.06\n"
    try:
        checker.check(text, totals_of(1709, 1880))
    except ValueError as exc:
        assert "one fact, one home" in str(exc)
    else:
        raise AssertionError("two disagreeing floor literals passed silently")


def test_missing_floor_home_fails_closed():

    try:
        checker.check("- run: python -m pytest -q tests\n", totals_of(1709, 1880))
    except ValueError as exc:
        assert "single home is gone" in str(exc)
    else:
        raise AssertionError("check went green with no floor to compare against")


# ── the CLI surface, as CI invokes it ──────────────────────────────────────


def test_cli_matches_the_repo_workflow(tmp_path):
    """The CLI, fed THIS repo's ci.yml and a coverage JSON carrying THIS tree's
    real measurement (1717 of 1880 = 91.3298 %, the value both host profiles
    now produce after #141), must exit 0. This is the CI step's own contract,
    asserted locally: the step chains pytest's JSON to this script, so if the
    floor literal and the tree drift apart, THIS test goes red before CI does.
    The measurement is NOT a fixture constant -- the assertion below names it,
    so a PR that changes the denominator flags the pair to re-measure."""
    # The measurement is DERIVED from ci.yml's own `TOTAL is now N % (A of B stmts)`
    # line -- the ONE home of the live counts -- so this fixture cannot go stale
    # against the workflow it checks (a typed 1717/1880 would silently certify an
    # older tree the day the denominator moves).
    import re
    wf = (ROOT / ".github/workflows/ci.yml").read_text()
    m = re.search(r"TOTAL is now [0-9.]+ % \((\d+) of (\d+) stmts\)", wf)
    assert m, "ci.yml lost its measurement line: the pair has no home to read"
    cov = write_cov(tmp_path, totals_of(int(m.group(1)), int(m.group(2))))
    r = run_checker("--json", str(cov), "--workflow",
                    str(ROOT / ".github/workflows/ci.yml"))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "is fresh" in r.stdout


def test_cli_fails_on_a_stale_workflow_fixture(tmp_path):
    cov = write_cov(tmp_path, totals_of(1717, 1880))
    stale = tmp_path / "ci_stale.yml"
    stale.write_text(wf_text("90.74"), encoding="utf-8")
    r = run_checker("--json", str(cov), "--workflow", str(stale))
    assert r.returncode == 1
    # The report goes to STDOUT (it is the check's own output, like ruff's);
    # only the cannot-run errors go to stderr. Pinned here so CI's log keeps
    # both streams in the right order.
    assert "STALE" in r.stdout, r.stdout + r.stderr


def test_cli_fails_closed_without_the_json(tmp_path):
    """Forgetting `--cov-report=json:cov.json` in the step would otherwise make
    the slack check read a stale or absent file -- and a check that runs on
    yesterday's data certifies yesterday."""
    r = run_checker("--json", str(tmp_path / "absent.json"),
                    "--workflow", str(ROOT / ".github/workflows/ci.yml"))
    assert r.returncode == 1
    assert "not found" in r.stderr


def test_cli_fails_closed_on_unparseable_json(tmp_path):
    path = tmp_path / "cov.json"
    path.write_text("{not json", encoding="utf-8")
    r = run_checker("--json", str(path),
                    "--workflow", str(ROOT / ".github/workflows/ci.yml"))
    assert r.returncode == 1
    assert "not valid JSON" in r.stderr


def test_checker_lints_under_the_project_rule_set():
    """scripts/ gets the FULL ruff rule set in CI (#108) -- if this file drifts
    out of it, the step itself goes red and the slack check is dead weight
    in a red job. ci.yml runs ruff over scripts/, so this asserts the same
    gate locally without waiting for CI."""
    cmd = (["ruff"] if shutil.which("ruff")
           else [sys.executable, "-m", "ruff"])
    if cmd[0] != "ruff" and importlib.util.find_spec("ruff") is None:
        pytest.skip("ruff neither on PATH nor importable: CI's scripts/ step "
                    "covers this gate")
    cmd += ["check", str(CHECKER)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
