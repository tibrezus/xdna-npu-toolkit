"""#177 part 2: packaging artifacts — .deb, AUR PKGBUILD, end-user container.

Device-free and root-free. The .deb is built with the repo's own stdlib builder
(`packaging/deb/build_deb.py`), parsed back as an ar archive, and its extracted
console scripts are actually smoke-run (`--help`) -- which is what "installs the
same console scripts" means here. The AUR PKGBUILD is parsed by makepkg when the
host has it (skipped elsewhere: the CI runner is Ubuntu) and pinned to one home
for its version/entry points regardless. The container files are checked
statically (no docker daemon in CI).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# same pattern as tests/test_packaging.py: metadata parsing needs tomllib (3.11+),
# while the declared floor is 3.9 -- skip with that stated reason on older interpreters
tomllib = pytest.importorskip("tomllib")
sys.path.insert(0, str(ROOT / "packaging" / "deb"))


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _version() -> str:
    import xdna_npu

    return xdna_npu.__version__


def _ar_members(blob: bytes) -> list[tuple[str, bytes]]:
    """Parse an ar v2 archive and check the format invariants a .deb needs."""
    assert blob.startswith(b"!<arch>\n"), "missing ar magic"
    pos, out = 8, []
    while pos < len(blob):
        hdr = blob[pos:pos + 60]
        assert len(hdr) == 60, "truncated ar header"
        assert hdr[58:60] == b"`\n", hdr[58:60]
        name = hdr[0:16].decode().rstrip()
        size = int(hdr[48:58].decode().strip())
        data = blob[pos + 60:pos + 60 + size]
        assert len(data) == size
        out.append((name, data))
        pos += 60 + size + (size % 2)
    assert pos == len(blob), "trailing bytes or bad padding"
    return out


def _tar_members(raw_gz: bytes) -> dict[str, tuple[int, bytes]]:
    with tarfile.open(fileobj=io.BytesIO(raw_gz), mode="r:gz") as tar:
        out = {}
        for m in tar.getmembers():
            assert m.mtime == 0 and m.uid == 0 and m.gid == 0, m.name
            f = tar.extractfile(m) if m.isfile() else None
            out[m.name] = (m.mode, f.read() if f else b"")
        return out


def _build_deb(tmp_path: Path) -> tuple[Path, list[tuple[str, bytes]]]:
    out = subprocess.run(
        [sys.executable, str(ROOT / "packaging" / "deb" / "build_deb.py"),
         "--root", str(ROOT), "--out", str(tmp_path)],
        capture_output=True, text=True, check=True)
    deb = Path(out.stdout.strip().splitlines()[-1])
    assert deb.is_file() and deb.name == f"xdna-npu-toolkit_{_version()}_all.deb"
    return deb, _ar_members(deb.read_bytes())


def test_deb_is_a_wellformed_ar_with_the_three_members(tmp_path):
    _deb, members = _build_deb(tmp_path)
    assert [n for n, _ in members] == ["debian-binary", "control.tar.gz", "data.tar.gz"]
    assert dict(members)["debian-binary"] == b"2.0\n"
    for name in ("control.tar.gz", "data.tar.gz"):
        assert dict(members)[name][:2] == b"\x1f\x8b", f"{name} not gzip"


def test_control_fields_and_md5sums_match_the_data_tar(tmp_path):
    _deb, members = _build_deb(tmp_path)
    by_name = dict(members)
    control = _tar_members(by_name["control.tar.gz"])
    assert set(control) >= {"./control", "./md5sums"}
    text = control["./control"][1].decode()
    fields = dict(line.split(": ", 1) for line in text.splitlines()
                  if line and not line.startswith(" ") and ": " in line)
    assert fields["Package"] == "xdna-npu-toolkit"
    assert fields["Version"] == _version()
    assert fields["Architecture"] == "all"
    assert "python3 (>= 3.9)" in fields["Depends"]
    # engine/cli.py imports numpy at module top: the declared dependency is REAL
    # (without it `xdna-embed --help` fails on a stock Debian box)
    assert "python3-numpy" in fields["Depends"]
    assert fields["Homepage"].endswith("xdna-npu-toolkit")
    data = _tar_members(by_name["data.tar.gz"])
    listed = {}
    for line in control["./md5sums"][1].decode().splitlines():
        digest, path = line.split("  ", 1)
        listed[path] = digest
    actual = {name[len("./"):]: hashlib.md5(mode_data[1]).hexdigest()
              for name, mode_data in data.items()}
    assert listed == actual and listed, "md5sums must cover every data file"


def test_extracted_console_scripts_match_pyproject_and_run(tmp_path):
    _deb, members = _build_deb(tmp_path)
    root = tmp_path / "installed"
    root.mkdir()
    with tarfile.open(fileobj=io.BytesIO(dict(members)["data.tar.gz"]),
                      mode="r:gz") as tar:
        tar.extractall(root, filter="data")
    scripts = _pyproject()["project"]["scripts"]
    packages = set(_pyproject()["tool"]["setuptools"]["packages"])
    assert scripts, "pyproject declares no console scripts"
    # The runner executes the launcher through runpy and then records WHERE
    # every imported module of the shipped packages came from. The extracted
    # tree is what must satisfy the imports -- on a dev box or a CI runner a
    # real/editable copy is installed in site-packages, so `--help` exiting 0
    # alone would not prove the launcher found its own install root.
    runner = tmp_path / "runner.py"
    runner.write_text(
        "import json, os, runpy, sys\n"
        "target = sys.argv[1]\n"
        "sys.argv = sys.argv[1:]\n"
        "try:\n"
        "    runpy.run_path(target, run_name='__main__')\n"
        "except SystemExit as e:\n"
        "    code = e.code or 0\n"
        "else:\n"
        "    code = 0\n"
        "origins = {n: getattr(m, '__file__', '') for n, m in sys.modules.items()}\n"
        "with open(os.environ['SMOKE_ORIGINS'], 'w') as f:\n"
        "    json.dump(origins, f)\n"
        "sys.exit(code)\n")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    for name in scripts:
        p = root / "usr" / "bin" / name
        assert p.is_file(), f"no launcher for {name}"
        assert p.stat().st_mode & 0o111, f"{name} is not executable"
        origins_file = tmp_path / f"origins-{name}.json"
        env["SMOKE_ORIGINS"] = str(origins_file)
        # cwd is tmp, not the repo: only the extracted install tree + site deps
        proc = subprocess.run([sys.executable, str(runner), str(p), "--help"],
                              cwd=tmp_path, capture_output=True, text=True,
                              env=env, timeout=60)
        assert proc.returncode == 0, f"{name} --help failed: {proc.stderr[-400:]}"
        assert "usage:" in proc.stdout.lower()
        assert name in proc.stdout
        origins = json.loads(origins_file.read_text())
        root_str = str(root.resolve())
        for mod, origin in origins.items():
            if mod.split(".")[0] in packages:
                assert origin.startswith(root_str), (
                    f"{name} imported {mod} from {origin}, not the extracted "
                    f"install tree {root_str}: the launcher's root is wrong")
        # the launcher must actually have loaded its own package
        assert any(m.split(".")[0] == "xdna_npu" and o.startswith(root_str)
                   for m, o in origins.items()), origins


def test_pkgbuild_matches_the_one_version_home_and_the_packaging_contract():
    pkgbuild = (ROOT / "packaging" / "aur" / "PKGBUILD").read_text()
    assert f"pkgver={_version()}\n" in pkgbuild
    assert "python -m installer --destdir=\"$pkgdir\"" in pkgbuild
    assert "python -m build --wheel --no-isolation" in pkgbuild
    assert "depends=('python' 'python-numpy')" in pkgbuild
    assert re.search(r"^sha256sums=\('(?:SKIP|[0-9a-f]{64})'\)$", pkgbuild, re.M), \
        "PKGBUILD sha256sums must be SKIP (pre-tag) or one 64-hex checksum"
    for extra in _pyproject()["project"]["optional-dependencies"]["serve"]:
        # each serve extra must be named in optdepends (python-<name> AUR style)
        assert extra.replace("_", "-") in pkgbuild, f"optdepends missing {extra}"
    bash = shutil.which("bash")
    assert bash, "bash is required for the PKGBUILD syntax check"
    subprocess.run([bash, "-n", str(ROOT / "packaging" / "aur" / "PKGBUILD")],
                   check=True)
    makepkg = shutil.which("makepkg")
    if makepkg:
        info = subprocess.run([makepkg, "--printsrcinfo"],
                              cwd=ROOT / "packaging" / "aur",
                              capture_output=True, text=True)
        assert info.returncode == 0, info.stderr
        assert f"pkgver = {_version()}" in info.stdout
        assert "pkgname = xdna-npu-toolkit" in info.stdout


def test_cli_container_installs_the_same_packages_and_smokes_diagnostics():
    df = (ROOT / "containers" / "cli" / "Dockerfile").read_text()
    m = re.search(r"^FROM python:(\d+)\.(\d+)-slim AS base$", df, re.M)
    assert m, "containers/cli/Dockerfile must use a slim Python base image"
    floor = re.search(r">=(\d+)\.(\d+)",
                      _pyproject()["project"]["requires-python"])
    assert floor, "pyproject requires-python must declare a >=X.Y floor"
    assert (int(m.group(1)), int(m.group(2))) >= (
        int(floor.group(1)), int(floor.group(2))), (
            "container Python must be at least the declared project floor")
    assert "ARG EXTRAS=" in df
    assert 'pip install --no-cache-dir ".${EXTRAS}"' in df
    assert "xdna-npu --help > /dev/null" in df
    assert 'ENTRYPOINT ["xdna-npu"]' in df
    assert "USER 65534:65534" in df and "root" not in df.split("USER ")[1][:6]
    for pkg in _pyproject()["tool"]["setuptools"]["packages"]:
        assert f"COPY {pkg} ./{pkg}" in df, f"container missing package {pkg}"
    compose = (ROOT / "containers" / "cli" / "docker-compose.yml").read_text()
    assert "dockerfile: containers/cli/Dockerfile" in compose
    assert 'command: ["probe"]' in compose
