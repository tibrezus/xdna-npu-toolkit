"""#208: published NPU-stack/serving image contracts (device-free, no Docker)."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "containers" / "npu-stack" / "Dockerfile"
ENTRYPOINT = ROOT / "containers" / "npu-stack" / "entrypoint.sh"


def test_npu_stack_dockerfile_has_runtime_and_serve_targets_and_nonroot_contract():
    text = DOCKERFILE.read_text(encoding="utf-8")
    for needle in (
        "FROM archlinux:latest AS base",
        "FROM base AS runtime",
        "FROM runtime AS serve",
        "ARG XRT_VER='1%3A2.21.75-2'",
        "ARG PLUG_VER='1%3A2.21.75-2'",
        "ARG BOOST_VER='boost-libs-1.89.0-1'",
        "XDNA_SYSTEM_SITE=/usr/lib/python3.14/site-packages",
        "python3 -m venv /opt/venv",
        "'.[serve]'",
        "COPY containers/npu-stack/entrypoint.sh /usr/local/bin/xdna-entrypoint",
        "USER 65534:65534",
        'VOLUME ["/cache"]',
        "XDG_CACHE_HOME=/cache",
        "HF_HOME=/cache/huggingface",
        'ENTRYPOINT ["/usr/local/bin/xdna-entrypoint"]',
        "EXPOSE 8080",
        "HEALTHCHECK",
        "http://127.0.0.1:8080/health?deep=1",
        'CMD ["xdna-embed", "server", "-m", "minilm", "-b", "npu",',
        "chown -R 65534:65534 /cache",
    ):
        assert needle in text, f"Dockerfile missing {needle!r}"
    assert "$HOME/source/NPU" not in text
    assert "/repo" not in text
    # the runtime installs the project before the serve target inherits it;
    # serve must not re-install or duplicate the XRT package download.
    runtime, serve = text.split("FROM runtime AS serve", 1)
    assert "pacman -S" not in serve and "pip install" not in serve
    assert "runtime" in runtime


def test_entrypoint_dispatches_both_console_scripts_and_default_command(tmp_path):
    sh = shutil.which("sh")
    assert sh, "sh is required for the container entrypoint syntax check"
    subprocess.run([sh, "-n", str(ENTRYPOINT)], check=True)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("xdna-npu", "xdna-embed", "python"):
        script = bindir / name
        script.write_text('#!/bin/sh\nprintf "%s %s\\n" "$0" "$*"\n', encoding="utf-8")
        script.chmod(0o755)
    env = dict(os.environ, PATH=f"{bindir}:/usr/bin:/bin")
    cases = [
        ([], "xdna-npu --help"),
        (["probe", "--json"], "xdna-npu probe --json"),
        (["--version"], "xdna-npu --version"),
        (["xdna-npu", "doctor"], "xdna-npu doctor"),
        (["xdna-embed", "server", "-m", "minilm"], "xdna-embed server -m minilm"),
        (["python", "-m", "engine.cli", "--version"], "python -m engine.cli --version"),
    ]
    for args, expected in cases:
        proc = subprocess.run(
            [sh, str(ENTRYPOINT), *args], capture_output=True, text=True,
            env=env, timeout=30)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip().endswith(expected), (args, proc.stdout)


def test_published_images_are_documented_with_prepare_runbook_and_digests():
    import xdna_npu

    version = xdna_npu.__version__
    doc = (ROOT / "containers" / "npu-stack" / "README.md").read_text(encoding="utf-8")
    for needle in (
        f"ghcr.io/tibrezus/xdna-npu-stack:{version}",
        f"ghcr.io/tibrezus/xdna-embed:{version}",
        "docker volume create xdna-npu-cache",
        "xdna-embed prepare minilm",
        "xdna-embed server",
        "/health?deep=1",
        "--device /dev/accel/accel0",
        "--ulimit memlock=-1:-1",
        "UID 65534",
        "non-root",
        "@sha256:<digest>",
        "docker build -f containers/npu-stack/Dockerfile --target runtime",
        "--target serve",
    ):
        assert needle in doc, f"containers/npu-stack/README.md missing {needle!r}"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "containers/npu-stack/README.md" in readme
    assert f"ghcr.io/tibrezus/xdna-npu-stack:{version}" in readme
    engine_doc = (ROOT / "engine" / "README.md").read_text(encoding="utf-8")
    assert f"ghcr.io/tibrezus/xdna-embed:{version}" in engine_doc
    assert "xdna-embed prepare minilm" in engine_doc
    releasing = (ROOT / "RELEASING.md").read_text(encoding="utf-8")
    for needle in ("xdna-npu-stack", "xdna-embed", "image-digest-", "@sha256:<digest>"):
        assert needle in releasing, f"RELEASING.md missing {needle!r}"


def test_local_run_script_uses_cache_volume_not_host_source_tree():
    run = (ROOT / "containers" / "npu-stack" / "run.sh").read_text(encoding="utf-8")
    assert "$HOME/source/NPU" not in run
    assert "CACHE_VOL:-xdna-npu-cache" in run
    assert '"$CACHE_VOL:/cache"' in run
    assert "XDG_CACHE_HOME=/cache" in run
    assert "legacy_mounts" in run
    bash = shutil.which("bash")
    assert bash, "bash is required for run.sh syntax check"
    subprocess.run([bash, "-n", str(ROOT / "containers" / "npu-stack" / "run.sh")],
                   check=True)
