"""install.sh: PyPI-first released-artifact installer + explicit dev fallback (#206).

The default path fetches PyPI JSON metadata, downloads the wheel, verifies its
SHA-256, installs it into an isolated venv, and writes shims. All network calls
are fake `curl` scripts and the wheel is a real (minimal) wheel built in
tmp_path, so the tests exercise real pip/venv installation without a network.
The explicit `--dev` clone/tarball fallback is covered separately.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSTALL = ROOT / "install.sh"


def _write_exec(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _make_wheel(path: Path, version: str) -> str:
    """Write a minimal installable wheel and return its filename."""
    filename = f"xdna_npu_toolkit-{version}-py3-none-any.whl"
    dist = f"xdna_npu_toolkit-{version}.dist-info"
    files = {
        "xdna_npu/__init__.py": f'__version__ = "{version}"\n',
        "xdna_npu/__main__.py": (
            "import sys\n"
            "from . import __version__\n"
            "if '--version' in sys.argv[1:]:\n"
            "    print(f'xdna-npu {__version__}')\n"
            "else:\n"
            "    print('fake-install-ok')\n"
        ),
        "xdna_npu/unified.py": "print('fake-unified-ok')\n",
        "engine/__init__.py": "",
        "engine/__main__.py": "print('fake-engine-ok')\n",
        f"{dist}/METADATA": (
            "Metadata-Version: 2.1\n"
            "Name: xdna-npu-toolkit\n"
            f"Version: {version}\n"
            "Summary: fake wheel for installer tests\n"
            "Provides-Extra: serve\n"
        ),
        f"{dist}/WHEEL": (
            "Wheel-Version: 1.0\n"
            "Generator: test\n"
            "Root-Is-Purelib: true\n"
            "Tag: py3-none-any\n"
        ),
    }
    files[f"{dist}/RECORD"] = "".join(f"{name},,\n" for name in files)
    with zipfile.ZipFile(path, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)
    return filename


def _meta(wheel_path: Path, version: str, digest: str | None = None) -> dict:
    sha = digest or hashlib.sha256(wheel_path.read_bytes()).hexdigest()
    return {
        "info": {"version": version},
        "urls": [{
            "packagetype": "bdist_wheel",
            "filename": wheel_path.name,
            "url": f"https://files.pythonhosted.org/packages/fake/{wheel_path.name}",
            "digests": {"sha256": sha},
        }],
    }


def _fake_curl(fakebin: Path) -> None:
    _write_exec(fakebin / "curl",
                'out=""; prev=""; url=""\n'
                'for a in "$@"; do\n'
                '  if [ "$prev" = "-o" ]; then out="$a"; fi\n'
                '  case "$a" in http*) url="$a" ;; esac\n'
                '  prev="$a"\n'
                'done\n'
                '[ -n "$out" ] || exit 2\n'
                'case "$url" in\n'
                '  *.whl) cp "$FAKE_DIR/wheel.whl" "$out" ;;\n'
                '  */json) cp "$FAKE_DIR/meta.json" "$out" ;;\n'
                '  *) exit 22 ;;\n'
                'esac\n')


def _run_installer(tmp_path: Path, args: list[str], fakebin: Path,
                   home: Path, prefix: Path) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.update({
        "HOME": str(home),
        "PYTHON": sys.executable,
        "PATH": f"{fakebin}{os.pathsep}{env.get('PATH', '')}",
    })
    env.pop("XNPU_HOME", None)
    env.pop("PREFIX", None)
    env.pop("PYTHONPATH", None)
    return subprocess.run(["/usr/bin/env", "bash", str(INSTALL), *args],
                          cwd=tmp_path, env=env, capture_output=True,
                          text=True, timeout=180)


def _stage(tmp_path: Path, version: str = "0.1.0") -> tuple[Path, Path, Path, Path]:
    fake = tmp_path / "fake-pypi"
    fake.mkdir()
    wheel = tmp_path / f"wheel-{version}.whl"
    wheel_name = _make_wheel(wheel, version)
    # fake curl copies `wheel.whl`; the metadata carries the real filename.
    (fake / "wheel.whl").write_bytes(wheel.read_bytes())
    meta = _meta(wheel.rename(tmp_path / wheel_name), version)
    (fake / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    _fake_curl(fakebin)
    home = tmp_path / "home"
    home.mkdir()
    prefix = tmp_path / "prefix"
    return fake, fakebin, home, prefix


def _install(tmp_path, version="0.1.0", extra_args=()):
    fake, fakebin, home, prefix = _stage(tmp_path, version)
    env = {"FAKE_DIR": str(fake)}
    old = os.environ.copy()
    os.environ.update(env)
    try:
        proc = _run_installer(tmp_path, ["--version", f"v{version}",
                                         "--prefix", str(prefix), *extra_args],
                              fakebin, home, prefix)
    finally:
        os.environ.clear()
        os.environ.update(old)
    return proc, fake, fakebin, home, prefix


def _clean_env(prefix: Path) -> dict[str, str]:
    env = {
        "HOME": str(prefix.parent / "empty-home"),
        "PATH": "/usr/bin:/bin",
    }
    # CI toolcache interpreters can link libpython from their own lib dir; that
    # is part of the interpreter installation, not package configuration. Keep
    # it while still stripping PYTHONPATH/PYTHONHOME/package env.
    if os.environ.get("LD_LIBRARY_PATH"):
        env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
    return env


def _clean_shim(prefix: Path, name: str = "xdna-npu") -> subprocess.CompletedProcess:
    return subprocess.run([str(prefix / "bin" / name), "--version"],
                          cwd=prefix.parent, env=_clean_env(prefix),
                          capture_output=True, text=True, timeout=60)


def test_version_installs_released_wheel_and_shim_works_in_clean_env(tmp_path):
    proc, _, _, _, prefix = _install(tmp_path, "0.1.0")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Installed xdna-npu-toolkit 0.1.0" in proc.stdout
    assert (prefix / "bin" / "xdna").is_file()
    assert (prefix / "bin" / "xdna-npu").is_file()
    assert (prefix / "bin" / "xdna-embed").is_file()
    out = _clean_shim(prefix)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "xdna-npu 0.1.0"
    unified = _clean_shim(prefix, "xdna")
    assert unified.returncode == 0 and "fake-unified-ok" in unified.stdout
    # The isolated venv is real: no source checkout/PYTHONPATH needed.
    env = _clean_env(prefix)
    eng = subprocess.run([str(prefix / "bin" / "xdna-embed"), "--version"],
                         cwd=prefix.parent, env=env, capture_output=True,
                         text=True, timeout=60)
    assert eng.returncode == 0 and "fake-engine-ok" in eng.stdout


def test_default_version_uses_latest_pypi_metadata(tmp_path):
    fake, fakebin, home, prefix = _stage(tmp_path, "0.2.0")
    old = os.environ.copy()
    os.environ["FAKE_DIR"] = str(fake)
    try:
        proc = _run_installer(tmp_path, ["--prefix", str(prefix)], fakebin, home, prefix)
    finally:
        os.environ.clear()
        os.environ.update(old)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Installed xdna-npu-toolkit 0.2.0" in proc.stdout
    assert _clean_shim(prefix).stdout.strip() == "xdna-npu 0.2.0"


def test_with_engine_installs_the_serve_extra_and_engine_shim(tmp_path):
    proc, _, _, _, prefix = _install(tmp_path, "0.1.0", ["--with-engine"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "engine extra ([serve])" in proc.stdout
    out = _clean_shim(prefix, "xdna-embed")
    assert out.returncode == 0 and "fake-engine-ok" in out.stdout


def test_missing_wheel_in_metadata_fails_cleanly(tmp_path):
    fake, fakebin, home, prefix = _stage(tmp_path)
    meta = json.loads((fake / "meta.json").read_text())
    meta["urls"] = []
    (fake / "meta.json").write_text(json.dumps(meta))
    old = os.environ.copy()
    os.environ["FAKE_DIR"] = str(fake)
    try:
        proc = _run_installer(tmp_path, ["--version", "v0.1.0",
                                         "--prefix", str(prefix)],
                              fakebin, home, prefix)
    finally:
        os.environ.clear()
        os.environ.update(old)
    assert proc.returncode != 0
    assert "no wheel published" in proc.stderr
    assert not (prefix / "bin" / "xdna-npu").exists()


def test_bad_checksum_aborts_before_creating_a_venv(tmp_path):
    fake, fakebin, home, prefix = _stage(tmp_path)
    meta = json.loads((fake / "meta.json").read_text())
    meta["urls"][0]["digests"]["sha256"] = "0" * 64
    (fake / "meta.json").write_text(json.dumps(meta))
    old = os.environ.copy()
    os.environ["FAKE_DIR"] = str(fake)
    try:
        proc = _run_installer(tmp_path, ["--version", "v0.1.0",
                                         "--prefix", str(prefix)],
                              fakebin, home, prefix)
    finally:
        os.environ.clear()
        os.environ.update(old)
    assert proc.returncode != 0
    assert "checksum mismatch" in proc.stderr
    assert not (prefix / "bin" / "xdna-npu").exists()
    assert not (prefix / "share" / "xdna-npu-toolkit" / "venv").exists()


def test_upgrade_same_prefix_replaces_the_installed_version(tmp_path):
    proc1, fake, fakebin, home, prefix = _install(tmp_path, "0.1.0")
    assert proc1.returncode == 0, proc1.stderr
    assert _clean_shim(prefix).stdout.strip() == "xdna-npu 0.1.0"
    wheel = tmp_path / "wheel-0.2.0.whl"
    wheel_name = _make_wheel(wheel, "0.2.0")
    (fake / "wheel.whl").write_bytes(wheel.read_bytes())
    meta = _meta(wheel.rename(tmp_path / wheel_name), "0.2.0")
    (fake / "meta.json").write_text(json.dumps(meta))
    old = os.environ.copy()
    os.environ["FAKE_DIR"] = str(fake)
    try:
        proc2 = _run_installer(tmp_path, ["--version", "v0.2.0",
                                          "--prefix", str(prefix)],
                               fakebin, home, prefix)
    finally:
        os.environ.clear()
        os.environ.update(old)
    assert proc2.returncode == 0, proc2.stdout + proc2.stderr
    assert _clean_shim(prefix).stdout.strip() == "xdna-npu 0.2.0"


def test_uninstall_removes_shims_and_venv_and_is_idempotent(tmp_path):
    proc, _, fakebin, home, prefix = _install(tmp_path, "0.1.0")
    assert proc.returncode == 0, proc.stderr
    old = os.environ.copy()
    try:
        un = _run_installer(tmp_path, ["--uninstall", "--prefix", str(prefix)],
                            fakebin, home, prefix)
        again = _run_installer(tmp_path, ["--uninstall", "--prefix", str(prefix)],
                               fakebin, home, prefix)
    finally:
        os.environ.clear()
        os.environ.update(old)
    assert un.returncode == 0 and "Uninstalled" in un.stdout
    assert again.returncode == 0 and "Nothing to uninstall" in again.stdout
    assert not (prefix / "bin" / "xdna").exists()
    assert not (prefix / "bin" / "xdna-npu").exists()
    assert not (prefix / "bin" / "xdna-embed").exists()
    assert not (prefix / "share" / "xdna-npu-toolkit" / "venv").exists()


def test_path_warning_reports_exact_remediation_and_missing_bindir_is_ok(tmp_path):
    fake, fakebin, home, prefix = _stage(tmp_path)
    old = os.environ.copy()
    os.environ["FAKE_DIR"] = str(fake)
    try:
        proc = _run_installer(tmp_path, ["--version", "v0.1.0",
                                         "--prefix", str(prefix)],
                              fakebin, home, prefix)
    finally:
        os.environ.clear()
        os.environ.update(old)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "not on your PATH" in proc.stdout
    assert f'export PATH="{prefix / "bin"}:$PATH"' in proc.stdout
    assert (prefix / "bin" / "xdna-npu").is_file()


def test_missing_metadata_is_an_actionable_error(tmp_path):
    fake, fakebin, home, prefix = _stage(tmp_path)
    # Remove the fake curl's meta target by making the fake fail.
    _write_exec(fakebin / "curl", "exit 22\n")
    old = os.environ.copy()
    os.environ["FAKE_DIR"] = str(fake)
    try:
        proc = _run_installer(tmp_path, ["--version", "v0.1.0",
                                         "--prefix", str(prefix)],
                              fakebin, home, prefix)
    finally:
        os.environ.clear()
        os.environ.update(old)
    assert proc.returncode != 0
    assert "could not fetch PyPI metadata" in proc.stderr


# ─── explicit development/offline fallback ────────────────────────────────


def _fake_tree(root: Path) -> None:
    pkg = root / "xdna_npu"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('__version__ = "0.0-test"\n', encoding="utf-8")
    (pkg / "__main__.py").write_text("print('fake-install-ok')\n", encoding="utf-8")
    (pkg / "unified.py").write_text("print('fake-unified-ok')\n", encoding="utf-8")


def _run_dev_installer(tmp_path: Path, fakebin: Path, dest_name: str) -> tuple[Path, Path]:
    home = tmp_path / "home"
    home.mkdir(parents=True)
    dest = tmp_path / dest_name
    isolated_python = tmp_path / "isolated-python"
    _write_exec(isolated_python,
                f'exec {shlex.quote(sys.executable)} -S "$@"\n')
    env = os.environ.copy()
    env.update({
        "HOME": str(home),
        "XNPU_HOME": str(dest),
        "PYTHON": str(isolated_python),
        "PATH": f"{fakebin}{os.pathsep}{env.get('PATH', '')}",
    })
    proc = subprocess.run(["/usr/bin/env", "bash", str(INSTALL), "--dev"],
                          cwd=tmp_path, env=env, capture_output=True,
                          text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    shim = home / ".local" / "bin" / "xdna-npu"
    assert shim.is_file(), proc.stdout + proc.stderr
    return dest, shim


def _run_dev_shim(tmp_path: Path, shim: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["HOME"] = str(tmp_path / "home")
    proc = subprocess.run([str(shim), "--version"], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "fake-install-ok" in proc.stdout
    return proc


def test_dev_git_clone_shim_runs_from_an_unrelated_directory(tmp_path):
    src = tmp_path / "checkout"
    _fake_tree(src)
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    _write_exec(
        fakebin / "git",
        'if [ "$1" = "clone" ]; then\n'
        '  dest="${@: -1}"\n'
        '  cp -R "$FAKE_SRC" "$dest"\n'
        '  mkdir -p "$dest/.git"\n'
        '  exit 0\n'
        'fi\n'
        'exit 0\n')
    os.environ["FAKE_SRC"] = str(src)
    try:
        dest, shim = _run_dev_installer(tmp_path, fakebin, "installed-git")
    finally:
        os.environ.pop("FAKE_SRC", None)
    assert (dest / "xdna_npu" / "__main__.py").is_file()
    _run_dev_shim(tmp_path, shim)


def test_dev_tarball_fallback_creates_dest_and_installs_a_working_shim(tmp_path):
    src = tmp_path / "archive-tree"
    _fake_tree(src)
    archive = tmp_path / "main.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(src, arcname="xdna-npu-toolkit-main")
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    _write_exec(fakebin / "git", "exit 1\n")
    _write_exec(fakebin / "curl", 'cat "$FAKE_ARCHIVE"\n')
    old_archive = os.environ.get("FAKE_ARCHIVE")
    os.environ["FAKE_ARCHIVE"] = str(archive)
    try:
        dest, shim = _run_dev_installer(tmp_path, fakebin, "installed-tar")
    finally:
        if old_archive is None:
            os.environ.pop("FAKE_ARCHIVE", None)
        else:
            os.environ["FAKE_ARCHIVE"] = old_archive
    assert (dest / "xdna_npu" / "__main__.py").is_file()
    _run_dev_shim(tmp_path, shim)


def test_release_coordinates_are_explicit_and_match_pyproject():
    """No duplicated version/URL drift: install.sh owns the release coordinates
    as named constants, pinned to pyproject's package name and the public PyPI
    host. (The version itself is resolved from the release metadata, never
    hard-coded in install.sh.)"""
    script = INSTALL.read_text(encoding="utf-8")
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'name = "xdna-npu-toolkit"' in pyproject
    assert 'PACKAGE="xdna-npu-toolkit"' in script
    assert 'REPO="tibrezus/xdna-npu-toolkit"' in script
    assert 'PYPI_BASE="https://pypi.org/pypi/${PACKAGE}"' in script
    assert "v0.1.0" not in script.split("# Released-artifact path", 1)[1], \
        "install.sh must not hard-code a release version"


def test_help_lists_every_installer_option(tmp_path):
    proc = subprocess.run(["/usr/bin/env", "bash", str(INSTALL), "--help"],
                          cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0
    for opt in ("--version", "--with-engine", "--prefix", "--uninstall", "--dev"):
        assert opt in proc.stdout, opt
