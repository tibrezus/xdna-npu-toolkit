#!/usr/bin/env python3
"""Generate docs/capability-matrix.md from xdna_npu/capabilities.py (#177).

Usage:
    python scripts/gen_capability_matrix.py           # write the file
    python scripts/gen_capability_matrix.py --check   # exit 1 if stale
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "capability-matrix.md"
sys.path.insert(0, str(ROOT))

from xdna_npu.capabilities import render_matrix  # noqa: E402 -- needs the path insert above


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    text = render_matrix()
    if "--check" in args:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != text:
            print(f"{OUT} is stale; run python scripts/gen_capability_matrix.py")
            return 1
        print(f"{OUT} is up to date ({len(text)} bytes)")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
