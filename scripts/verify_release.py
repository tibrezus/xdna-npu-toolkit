#!/usr/bin/env python3
"""Verify a release tag against the single version home (#193).

Usage:
    python scripts/verify_release.py v0.1.0 [--root PATH]

The release workflow runs this BEFORE building anything. It refuses:
  * a tag that is not ``vMAJOR.MINOR.PATCH``;
  * a tag that does not equal ``v`` + ``xdna_npu.__version__`` (the single home,
    re-exported by engine/__init__.py and pinned to packaging metadata by
    tests/test_single_source.py);
  * a pyproject that stopped deriving its version from that home (a literal
    version = third copy that drifts silently);
  * a malformed version literal in xdna_npu/__init__.py.

Exit 0 prints the verified version; exit 1 prints every problem to stderr.
Stdlib only and no tomllib: scripts are dev tooling, but this one is also
exercised by the floor-band test job on 3.9, so the pyproject check parses the
two TOML sections it needs with a line reader (the values are literals).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG_RE = re.compile(r"^v(\d+\.\d+\.\d+)$")
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")


def package_version(root: Path) -> str:
    text = (root / "xdna_npu" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.M)
    if not m:
        raise ValueError("cannot read __version__ from xdna_npu/__init__.py")
    return m.group(1)


def _toml_sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        m = re.match(r"^\s*\[([^\[\]]+)\]\s*$", line)
        if m:
            current = m.group(1).strip()
            sections.setdefault(current, [])
            continue
        if current is not None:
            sections[current].append(line)
    return sections


def _pyproject_version_problems(root: Path) -> list[str]:
    path = root / "pyproject.toml"
    if not path.is_file():
        return ["pyproject.toml is missing"]
    text = path.read_text(encoding="utf-8")
    sections = _toml_sections(text)
    project = sections.get("project", [])
    dynamic_ok = False
    literal = []
    for line in project:
        if re.match(r"^\s*version\s*=", line):
            literal.append(line.strip())
        m = re.match(r"^\s*dynamic\s*=\s*\[([^\]]*)\]", line)
        if m and re.search(r'["\']version["\']', m.group(1)):
            dynamic_ok = True
    problems = []
    if literal:
        problems.append(
            "pyproject [project] has a literal version line "
            f"({literal[0]!r}): the version must have ONE home, "
            "xdna_npu.__version__ (dynamic = [\"version\"])")
    if not dynamic_ok:
        problems.append(
            "pyproject [project] does not declare dynamic = [\"version\"]: "
            "the version must come from xdna_npu.__version__")
    setuptools_dyn = sections.get("tool.setuptools.dynamic", [])
    attr_ok = any(
        re.match(
            r'^\s*version\s*=\s*\{\s*attr\s*=\s*["\']'
            r'xdna_npu\.__version__["\']\s*\}\s*$',
            line,
        )
        for line in setuptools_dyn
    )
    if not attr_ok:
        problems.append(
            "pyproject [tool.setuptools.dynamic] does not derive version from "
            'attr = "xdna_npu.__version__"')
    return problems


def check_release(root: Path, tag: str) -> list[str]:
    """Return every release-tag/version problem (empty list = verified)."""
    root = Path(root)
    problems: list[str] = []
    m = TAG_RE.match(tag)
    if not m:
        problems.append(
            f"tag {tag!r} is not vMAJOR.MINOR.PATCH (e.g. v0.1.0)")
    try:
        version = package_version(root)
    except (OSError, ValueError) as exc:
        return problems + [str(exc)]
    if not VERSION_RE.match(version):
        problems.append(
            f"xdna_npu.__version__ {version!r} is not MAJOR.MINOR.PATCH "
            "(PEP 440 release form)")
    if m and m.group(1) != version:
        problems.append(
            f"tag {tag!r} does not match v{version!r} from "
            "xdna_npu.__version__")
    problems.extend(_pyproject_version_problems(root))
    problems.extend(_changelog_problems(root, version))
    return problems


def _changelog_problems(root: Path, version: str) -> list[str]:
    """The release notes home: CHANGELOG.md must carry a heading for version."""
    path = root / "CHANGELOG.md"
    if not path.is_file():
        return ["CHANGELOG.md is missing (release notes verification)"]
    text = path.read_text(encoding="utf-8")
    if not re.search(rf"^##\s+\[?v?{re.escape(version)}\]?(?:\s|$)", text, re.M):
        return [f"CHANGELOG.md has no '## [{version}]' section (release notes verification)"]
    return []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tag", help="release tag, e.g. v0.1.0")
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args(argv)
    problems = check_release(args.root, args.tag)
    if problems:
        for p in problems:
            print(f"release check: {p}", file=sys.stderr)
        return 1
    version = args.tag[1:]
    print(
        f"{args.tag} verified: matches xdna_npu.__version__ {version} and "
        "pyproject derives its version from that single home")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
