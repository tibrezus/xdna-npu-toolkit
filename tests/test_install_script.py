"""install.sh: the one-shot installer must produce a runnable shim.

The README advertises `curl .../install.sh | bash`; the shim used to invoke
`python3 -m xdna_npu` without putting the cloned tree on PYTHONPATH, so it
failed with `No module named xdna_npu` from any directory outside the checkout.
The tarball fallback also extracted into `$DEST` without creating it first.
Both paths are exercised here with fake `git`/`curl` on PATH, no network.
"""
from __future__ import annotations

import os
import shlex
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSTALL = ROOT / "install.sh"


def _write_exec(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _fake_tree(root: Path) -> None:
    pkg = root / "xdna_npu"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('__version__ = "0.0-test"\n', encoding="utf-8")
    (pkg / "__main__.py").write_text(
        "print('fake-install-ok')\n", encoding="utf-8")


def _run_installer(tmp_path: Path, fakebin: Path, dest_name: str) -> tuple[Path, Path]:
    home = tmp_path / "home"
    (home / ".local" / "bin").mkdir(parents=True)
    dest = tmp_path / dest_name
    # -S excludes site-packages (this dev checkout has an editable install that
    # would otherwise satisfy `import xdna_npu` even without the shim's
    # PYTHONPATH) while still honouring PYTHONPATH.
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
    proc = subprocess.run(["/usr/bin/env", "bash", str(INSTALL)],
                          cwd=tmp_path, env=env, capture_output=True,
                          text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    shim = home / ".local" / "bin" / "xdna-npu"
    assert shim.is_file(), proc.stdout + proc.stderr
    return dest, shim


def _run_shim(tmp_path: Path, shim: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["HOME"] = str(tmp_path / "home")
    proc = subprocess.run([str(shim), "--version"], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "fake-install-ok" in proc.stdout
    return proc


def test_git_clone_shim_runs_from_an_unrelated_directory(tmp_path):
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
        dest, shim = _run_installer(tmp_path, fakebin, "installed-git")
    finally:
        os.environ.pop("FAKE_SRC", None)
    assert (dest / "xdna_npu" / "__main__.py").is_file()
    _run_shim(tmp_path, shim)


def test_tarball_fallback_creates_dest_and_installs_a_working_shim(tmp_path):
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
        dest, shim = _run_installer(tmp_path, fakebin, "installed-tar")
    finally:
        if old_archive is None:
            os.environ.pop("FAKE_ARCHIVE", None)
        else:
            os.environ["FAKE_ARCHIVE"] = old_archive
    assert (dest / "xdna_npu" / "__main__.py").is_file()
    _run_shim(tmp_path, shim)
