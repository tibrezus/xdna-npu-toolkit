#!/usr/bin/env python3
"""Build a dependency-free Debian package of the toolkit (#177).

Stdlib only (dev tooling, so tomllib/3.11+ is allowed -- see pyproject.toml's
floor-scope comment): writes a real ar-v2 `.deb` containing `debian-binary`,
`control.tar.gz` (control + md5sums, root-owned, deterministic mtimes) and
`data.tar.gz` with

    /usr/lib/xdna-npu/{xdna_npu,engine,serve}   the shipped packages
    /usr/bin/<script>                           one launcher per [project.scripts]
    /usr/share/doc/xdna-npu-toolkit/            copyright + README

The launchers resolve their own install root from `__file__`, so the SAME
extracted tree runs in place -- which is how tests/test_packaging_artifacts.py
smokes `xdna-npu --help` and `xdna-embed --help` without root or dpkg-deb.
No maintainer scripts, no compiled data, Architecture: all.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import re
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "xdna-npu-toolkit"
MAINTAINER = "Tiberiu Rezus <82285915+tibrezus@users.noreply.github.com>"
HOMEPAGE = "https://github.com/tibrezus/xdna-npu-toolkit"
DESCRIPTION = (
    "Detect, validate, enable and assess the AMD XDNA NPU on Linux.\n"
    " Zero-dependency diagnostics (xdna-npu) plus the NPU embedding engine CLI\n"
    " (xdna-embed; math/runtime extras: pip install 'xdna-npu-toolkit[serve]')."
)
LAUNCHER = """#!/usr/bin/python3
import os
import sys

_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, os.path.join(_root, "lib", "xdna-npu"))
from {module} import {func}

sys.exit({func}())
"""


def version_from_package(root: Path) -> str:
    text = (root / "xdna_npu" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.M)
    if not m:
        raise SystemExit("cannot read __version__ from xdna_npu/__init__.py")
    return m.group(1)


def _pyproject(root: Path) -> dict:
    import tomllib

    return tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))


def scripts_from_pyproject(root: Path) -> dict[str, str]:
    return dict(_pyproject(root)["project"]["scripts"])


def packages_from_pyproject(root: Path) -> list[str]:
    return list(_pyproject(root)["tool"]["setuptools"]["packages"])


def _tar_gz(entries: list[tuple[str, int, bytes]]) -> bytes:
    """entries = [(path-with-./, mode, data)] -> deterministic .tar.gz bytes."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for name, mode, data in sorted(entries):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = mode
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = "root"
            tar.addfile(info, io.BytesIO(data))
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", filename="", mtime=0) as gz:
        gz.write(raw.getvalue())
    return out.getvalue()

def _ar(members: list[tuple[str, bytes]]) -> bytes:
    out = bytearray(b"!<arch>\n")
    for name, data in members:
        hdr = (f"{name:<16}{0:<12}{0:<6}{0:<6}{'100644':<8}{len(data):<10}`\n").encode()
        assert len(hdr) == 60, hdr
        out += hdr + data
        if len(data) % 2:
            out += b"\n"
    return bytes(out)


def build(root: Path, out_dir: Path, version: str | None = None) -> Path:
    root = root.resolve()
    version = version or version_from_package(root)
    scripts = scripts_from_pyproject(root)
    packages = packages_from_pyproject(root)
    data: list[tuple[str, int, bytes]] = []

    for pkg in packages:
        pkg_dir = root / pkg
        if not pkg_dir.is_dir():
            raise SystemExit(f"declared package directory missing: {pkg}")
        for path in sorted(pkg_dir.rglob("*")):
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            rel = path.relative_to(root).as_posix()
            if path.is_dir():
                continue
            data.append((f"./usr/lib/xdna-npu/{rel}", 0o644, path.read_bytes()))
    # packages with py.typed markers stay byte-identical to the tree; dirs come from files

    for name, entry in scripts.items():
        module, _, func = entry.partition(":")
        body = LAUNCHER.format(module=module, func=func).encode()
        data.append((f"./usr/bin/{name}", 0o755, body))

    data.append(("./usr/share/doc/xdna-npu-toolkit/copyright", 0o644,
                 (root / "LICENSE").read_text(encoding="utf-8").encode()))
    data.append(("./usr/share/doc/xdna-npu-toolkit/README.md", 0o644,
                 (root / "README.md").read_text(encoding="utf-8").encode()))


    md5 = "".join(
        f"{hashlib.md5(d).hexdigest()}  {n[len('./'):]}\n"
        for n, _m, d in sorted(data)
    ).encode()
    size_kb = sum(len(d) for _n, _m, d in data) // 1024
    control = (
        f"Package: {PACKAGE}\n"
        f"Version: {version}\n"
        f"Architecture: all\n"
        f"Maintainer: {MAINTAINER}\n"
        f"Depends: python3 (>= 3.9), python3-numpy\n"
        f"Recommends: python3-torch\n"
        f"Section: misc\n"
        f"Priority: optional\n"
        f"Homepage: {HOMEPAGE}\n"
        f"Description: {DESCRIPTION}\n"
        f" Installed-Size: {size_kb}\n"
    ).encode()

    control_members = [
        ("./control", 0o644, control),
        ("./md5sums", 0o644, md5),
    ]
    data_tar = _tar_gz(data)
    control_tar = _tar_gz(control_members)
    deb = _ar([
        ("debian-binary", b"2.0\n"),
        ("control.tar.gz", control_tar),
        ("data.tar.gz", data_tar),
    ])
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{PACKAGE}_{version}_all.deb"
    out.write_bytes(deb)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    ap.add_argument("--version", default=None)
    args = ap.parse_args(argv)
    out = build(args.root, args.out, args.version)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
