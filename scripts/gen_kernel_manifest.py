#!/usr/bin/env python3
"""Generate docs/kernel-library.md + docs/kernel-manifest.json from
xdna_npu/kernels.py (#21).

Usage:
    python scripts/gen_kernel_manifest.py                  # write both files
    python scripts/gen_kernel_manifest.py --check          # exit 1 if stale
    python scripts/gen_kernel_manifest.py --verify-dir DIR # check a build tree
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_MD = ROOT / "docs" / "kernel-library.md"
OUT_JSON = ROOT / "docs" / "kernel-manifest.json"
sys.path.insert(0, str(ROOT))

from xdna_npu.kernels import (  # noqa: E402 -- needs the path insert above
    manifest_json, render_library, verify_artifacts)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--verify-dir" in args:
        i = args.index("--verify-dir")
        if i + 1 >= len(args):
            print("--verify-dir needs a directory")
            return 2
        problems = verify_artifacts(Path(args[i + 1]))
        for p in problems:
            print(p)
        if problems:
            return 1
        print("artifacts match the manifest")
        return 0
    md, js = render_library(), manifest_json()
    if "--check" in args:
        stale = []
        if not OUT_MD.exists() or OUT_MD.read_text(encoding="utf-8") != md:
            stale.append(f"{OUT_MD} is stale; run python scripts/gen_kernel_manifest.py")
        if not OUT_JSON.exists() or OUT_JSON.read_text(encoding="utf-8") != js:
            stale.append(f"{OUT_JSON} is stale; run python scripts/gen_kernel_manifest.py")
        for s in stale:
            print(s)
        if stale:
            return 1
        print(f"{OUT_MD} and {OUT_JSON} are up to date ({len(md)} / {len(js)} bytes)")
        return 0
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(md, encoding="utf-8")
    OUT_JSON.write_text(js, encoding="utf-8")
    print(f"wrote {OUT_MD} and {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
