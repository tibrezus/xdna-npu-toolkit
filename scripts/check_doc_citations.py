#!/usr/bin/env python3
"""Verify every code citation in the architecture docs against current code.

CONTEXT.md and docs/adr/*.md are this repo's architecture map; they cite code
as `file:line`. Those citations were verified ONCE, when #87 landed. Every
measurement since then moved lines: the four env-var citations in CONTEXT.md
were wrong (39 -> 56, 84 -> 151, 406 -> 506, 293-294 -> 411-412), two frozen
provenance cites drifted, and 6 of its 13 module LOC figures were stale
(backends.py 549 vs 649). Nothing failed, because a wrong line number in prose
is not a test failure -- silent drift in the one document whose purpose is to
prevent drift (#100).

Accepted citation forms:

    file.py#symbol                preferred -- survives edits
    file.py:NN  /  file.py:NN-MM   allowed; the cited range must still contain
                                    the symbol the prose names beside it
    file.py                       existence only

A bare basename (`detect.py`) resolves when it is unique in the repo, so docs
stay readable while the check stays meaningful. A path that matches nothing is
an error: prose must not write a pseudo-path that looks like a citation.

Only BACKTICKED identifiers immediately before a citation are claims; prose
that merely names a file asserts nothing about a line, so it is not judged.

Usage:  scripts/check_doc_citations.py [DOC ...]   (default CONTEXT.md, docs/adr/*.md)
Exit 0 when every citation resolves, 1 printing one line per failure.
"""

import argparse
import ast
import re
import sys
from functools import lru_cache
from pathlib import Path

# 1 = path, 2 = ":NN"/":NN-MM", 3 = "#symbol"
CIT = re.compile(
    r"([A-Za-z0-9_./-]+\.py)"
    r"(?::([0-9]+(?:-[0-9]+)?)|#([A-Za-z_][A-Za-z0-9_]*))?"
)
# The backticked identifier the prose names just before a citation is the claim
# about that location. LOOKBEHIND lets a citation continued onto its own line
# still bind to the name it belongs to.
NEAR = re.compile(r"`([A-Za-z_][A-Za-z0-9_]{2,})`[^`]*$")
LOOKBEHIND = 200

SKIP_DIRS = {".git", "__pycache__", ".venv", "build", "dist", ".pytest_cache"}
INDEX: dict[str, list[Path]] = {}


def build_index() -> None:
    for p in Path(".").rglob("*.py"):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        INDEX.setdefault(str(p), []).append(p)
        INDEX.setdefault(p.name, []).append(p)


@lru_cache(maxsize=None)
def symbol_ranges(path: str) -> dict[int, str]:
    """line number -> name of the def/class enclosing it."""
    out: dict[int, str] = {}
    for node in ast.walk(ast.parse(Path(path).read_text())):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            end = node.end_lineno or node.lineno
            for ln in range(node.lineno, end + 1):
                out.setdefault(ln, node.name)
    return out


def resolve(fname: str, doc: Path) -> tuple[Path | None, str]:
    for cand in (Path(fname), doc.parent / fname):
        if cand.is_file():
            return cand, ""
    hits = INDEX.get(fname)
    if hits:
        return hits[0] if len(hits) == 1 else (None, f"ambiguous: {hits}"), ""
    base = Path(fname).name
    hits = INDEX.get(base)
    if hits and len(hits) == 1:
        return hits[0], ""
    return None, "no such file"


@lru_cache(maxsize=None)
def split(path: str) -> list[str]:
    return Path(path).read_text().splitlines()


def check(doc: Path) -> tuple[int, list[str]]:
    problems: list[str] = []
    count = 0
    text = doc.read_text()
    lines = text.splitlines()
    # offset -> line number, so one pass can report per-line numbers and still
    # look behind across a line break.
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
            if sym not in symbol_ranges(str(target)).values():
                problems.append(f"{doc}:{lineno}: {fname}#{sym} is not a def/class in {target}")
            continue
        if spec is None:
            continue

        src = split(str(target))
        lo, _, hi = spec.partition("-")
        lo = int(lo)
        hi = int(hi) if hi else lo
        if hi > len(src):
            problems.append(
                f"{doc}:{lineno}: {fname}:{spec} past end of {target} ({len(src)} lines)"
            )
            continue
        if not any(src[i].strip() for i in range(lo - 1, hi)):
            problems.append(f"{doc}:{lineno}: {fname}:{spec} -> blank line(s)")
            continue

        named = NEAR.search(text[max(0, m.start() - LOOKBEHIND): m.start()])
        if not named:
            continue
        name = named.group(1)
        rng = "\n".join(src[lo - 1: hi])
        if name in rng:
            continue
        owners = {symbol_ranges(str(target)).get(i) for i in range(lo, hi + 1)} - {None}
        where = f" (inside {sorted(owners)[0]})" if owners else " (module level)"
        problems.append(
            f"{doc}:{lineno}: {fname}:{spec} cited for {name!r} but lines "
            f"{lo}-{hi} hold {src[lo - 1].strip()[:60]!r}{where}"
        )
    return count, problems


LOC_TABLE = re.compile(r"^\|\s*`([A-Za-z0-9_./-]+\.py)`\s*\|\s*(\d+)\s*\|")


def check_loc_tables(doc: Path) -> list[str]:
    """The module table's LOC column is a claim too: it drifted in 6 of 13
    rows while every other check stayed green."""
    problems: list[str] = []
    for lineno, line in enumerate(doc.read_text().splitlines(), 1):
        m = LOC_TABLE.match(line)
        if not m:
            continue
        target = Path(m.group(1))
        if not target.exists():
            problems.append(f"{doc}:{lineno}: LOC row for missing file {m.group(1)}")
            continue
        actual = len(split(str(target)))
        if int(m.group(2)) != actual:
            problems.append(
                f"{doc}:{lineno}: {m.group(1)} LOC claimed {m.group(2)}, file is {actual}"
            )
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description="check doc code citations and LOC rows")
    ap.add_argument("docs", nargs="*", type=Path)
    args = ap.parse_args()
    build_index()
    docs = args.docs or [Path("CONTEXT.md"), *sorted(Path("docs/adr").glob("*.md"))]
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
    print(f"{total - failed}/{total} code citations resolve in {len(docs)} doc(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
