#!/usr/bin/env python3
"""Verify every code citation in the architecture docs against current code.

CONTEXT.md and docs/adr/*.md are this repo's architecture map; they cite code
as `file:line`. Those citations were verified ONCE, when #87 landed, then
drifted unnoticed: the four env-var cites in CONTEXT.md all pointed elsewhere
(39 -> 56, 84 -> 151, 406 -> 506, 293-294 -> 411-412) and 8 of 13 module LOC
rows were stale (`backends.py` 549 vs 649). A wrong line number in prose is
not a test failure -- that is silent drift in the one document whose purpose
is to prevent drift (#100).

Accepted citation forms:

    file.py#token               preferred -- survives edits. The token must
                                occur in the file's CODE (def, class, assigned
                                name, attribute, or string constant). A name
                                that appears ONLY in a comment or docstring
                                does not count: prose about code is not
                                evidence that the code is there.
    file.py:NN  /  file.py:NN-MM allowed when precision is wanted; the cited
                                range must still contain the name the prose
                                attaches to it.
    file.py                       existence only.

Path resolution is strict (review finding): a citation that spells a directory
(`site-packages/serve/x.py`, `totally/bogus/backends.py`) must exist AS WRITTEN.
Only a BARE basename gets a unique-match lookup, so docs stay readable without
the checker certifying a path that no longer exists.

Usage:  scripts/check_doc_citations.py [DOC ...]   (default CONTEXT.md + docs/adr/*.md)
Exit 0 when every citation resolves; exit 1 printing one line per failure.
"""

from __future__ import annotations  # PEP 604 union at line 134: CI runs this script on
# the interpreter that runs the suite, whose floor band is 3.9 (#138)
import argparse
import ast
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 1 = path, 2 = ":NN"/":NN-MM", 3 = "#token"
CIT = re.compile(
    r"([A-Za-z0-9_./-]+\.py)"
    r"(?::([0-9]+(?:-[0-9]+)?)|#([A-Za-z_][A-Za-z0-9_]*))?"
)
# Which identifier a citation makes a CLAIM about. The docs use two adjacent
# forms: "`NAME` (`file:line`)" and "`file:line` is `NAME`". Adjacency -- not a
# 200-char window -- is what works here (measured three ways):
#   * a lookbehind window reached across a sentence boundary and flagged two
#     CORRECT frozen cites, because `check_npu_geometry` sat earlier in the
#     sentence;
#   * scoping to the enclosing parenthetical group passed the dominant
#     "`NAME` (`file:line`)" form at ANY line, because the name sits OUTSIDE
#     the group;
#   * scoping to the group's CONTENTS fails on nested parens -- the frozen
#     assert line contains `f"compiled for M={self.M}"`.
# So: the nearest backticked name IMMEDIATELY before, or IMMEDIATELY after,
# separated only by whitespace / , / ( / ) / the word "is".
NEAR_BEFORE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]{2,})`[\s,()`]*$")
NEAR_AFTER = re.compile(r"^[\s,()`]*(?:is|of|via)?[\s,()`]*`([A-Za-z_][A-Za-z0-9_.]{2,})`")
SKIP_DIRS = {".git", "__pycache__", ".venv", "build", "dist", ".pytest_cache"}
INDEX: dict[str, list[Path]] = {}


def build_index() -> None:
    for p in ROOT.rglob("*.py"):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        INDEX.setdefault(str(p.relative_to(ROOT)), []).append(p)
        INDEX.setdefault(p.name, []).append(p)


@lru_cache(maxsize=None)
def tree(path: str) -> ast.AST:
    return ast.parse(Path(path).read_text())


@lru_cache(maxsize=None)
def code_names(path: str) -> set[str]:
    """Names that exist in this file's CODE: defs/classes, assigned and imported
    names, attributes, decorators, and string constants. Comments and docstrings
    are excluded by construction."""
    out: set[str] = set()
    for node in ast.walk(tree(path)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.add(node.value)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            out.add(node.name)
        elif isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, ast.Attribute):
            out.add(node.attr)
        elif isinstance(node, (ast.alias,)):
            out.add(node.asname or node.name)
    # docstrings carry prose that may mention identifiers; the Constant branch
    # above already added them, so drop module/class/function docstring values
    # to keep "prose about code" from certifying a citation.
    for node in ast.walk(tree(path)):
        if isinstance(
            node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            doc = ast.get_docstring(node, clean=False)
            if doc:
                out.discard(doc)
    return out


@lru_cache(maxsize=None)
def symbol_ranges(path: str) -> dict[int, str]:
    """line number -> name of the def/class enclosing it."""
    out: dict[int, str] = {}
    for node in ast.walk(tree(path)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            end = node.end_lineno or node.lineno
            for ln in range(node.lineno, end + 1):
                out.setdefault(ln, node.name)
    return out


@lru_cache(maxsize=None)
def literal_lines(path: str) -> dict[str, list[int]]:
    """value -> lines where it appears as a string LITERAL (quote-independent,
    comments excluded). Used for the token form's precision, and by
    tests/test_single_source.py-style guards."""
    out: dict[str, list[int]] = {}
    for node in ast.walk(tree(path)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.setdefault(node.value, []).append(node.lineno)
    return out


def resolve(fname: str, doc: Path) -> tuple[Path | None, str]:
    for cand in (ROOT / fname, doc.parent / fname, Path(fname)):
        if cand.is_file():
            return cand, ""
    if "/" in fname:
        return None, "no such file (a directory-qualified path must exist as written)"
    hits = INDEX.get(fname)
    if not hits:
        return None, "no such file"
    if len(hits) > 1:
        return None, "ambiguous basename: " + ", ".join(
            str(h.relative_to(ROOT)) for h in hits
        )
    return hits[0], ""


def claims_near(text: str, start: int, end: int) -> list[str]:
    """The backticked name the prose attaches to this citation, if any."""
    out: list[str] = []
    before = NEAR_BEFORE.search(text[:start])
    if before:
        out.append(before.group(1))
    after = NEAR_AFTER.match(text[end:])
    if after:
        out.append(after.group(1))
    return out


def check(doc: Path) -> tuple[int, list[str]]:
    problems: list[str] = []
    count = 0
    text = doc.read_text()
    lines = text.splitlines()
    starts: list[int] = [0]
    for ln in lines:
        starts.append(starts[-1] + len(ln) + 1)

    def lineno_at(off: int) -> int:
        lo, hi = 0, len(starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if starts[mid] <= off:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1

    for m in CIT.finditer(text):
        count += 1
        lineno = lineno_at(m.start())
        fname, spec, sym = m.group(1), m.group(2), m.group(3)
        target, why = resolve(fname, doc)
        if target is None:
            problems.append(f"{doc}:{lineno}: {fname} -- {why}")
            continue

        if sym:
            if sym not in code_names(str(target)):
                problems.append(
                    f"{doc}:{lineno}: {fname}#{sym} is not a def/class/name/string "
                    f"in {target.relative_to(ROOT)} (a name only in a comment does "
                    f"not count)"
                )
            continue
        if spec is None:
            continue

        src = target.read_text().splitlines()
        lo, _, hi = spec.partition("-")
        lo = int(lo)
        hi = int(hi) if hi else lo
        if hi > len(src):
            problems.append(
                f"{doc}:{lineno}: {fname}:{spec} past end of "
                f"{target.relative_to(ROOT)} ({len(src)} lines)"
            )
            continue
        if not any(src[i].strip() for i in range(lo - 1, hi)):
            problems.append(f"{doc}:{lineno}: {fname}:{spec} -> blank line(s)")
            continue

        names = claims_near(text, m.start(), m.end())
        if not names:
            continue
        cited = "\n".join(src[lo - 1: hi])
        # Satisfied when ANY attached name lands in the range, or when the
        # range sits INSIDE the symbol the prose names (a dataclass body cited
        # for its class: "NpuDevice (`detect.py:46-58`)").
        enclosing = {symbol_ranges(str(target)).get(i) for i in range(lo, hi + 1)} - {None}
        if any(n in cited for n in names) or any(n in enclosing for n in names):
            continue
        where = f" (inside {sorted(enclosing)[0]})" if enclosing else " (module level)"
        problems.append(
            f"{doc}:{lineno}: {fname}:{spec} cited near {names[:3]} but lines "
            f"{lo}-{hi} hold {src[lo - 1].strip()[:60]!r}{where}"
        )
    return count, problems


LOC_TABLE = re.compile(r"^\|\s*`([A-Za-z0-9_./-]+\.py)`\s*\|\s*(\d+)\s*\|\s*$|^\|\s*`([A-Za-z0-9_./-]+\.py)`\s*\|\s*(\d+)\s*\|")


def check_loc_tables(doc: Path) -> list[str]:
    """The module table's LOC column is a claim too: 6 of 13 rows were stale
    while every other check stayed green."""
    problems: list[str] = []
    for lineno, line in enumerate(doc.read_text().splitlines(), 1):
        m = LOC_TABLE.match(line)
        if not m:
            continue
        fname = m.group(1) or m.group(3)
        claimed = m.group(2) or m.group(4)
        target = ROOT / fname
        if not target.is_file():
            problems.append(f"{doc}:{lineno}: LOC row for missing file {fname}")
            continue
        actual = len(target.read_text().splitlines())
        if int(claimed) != actual:
            problems.append(
                f"{doc}:{lineno}: {fname} LOC claimed {claimed}, file is {actual}"
            )
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description="check doc code citations and LOC rows")
    ap.add_argument("docs", nargs="*", type=Path)
    args = ap.parse_args()
    build_index()
    docs = args.docs or [ROOT / "CONTEXT.md", *sorted((ROOT / "docs" / "adr").glob("*.md"))]
    total = failed = 0
    for doc in docs:
        if not doc.exists():
            print(f"missing doc: {doc}", file=sys.stderr)
            return 2
        n, problems = check(doc)
        total += n
        problems = problems + check_loc_tables(doc)
        failed += len(problems)
        for p in problems:
            print(p)
    print(f"{total} code citations checked in {len(docs)} doc(s); {failed} stale")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
