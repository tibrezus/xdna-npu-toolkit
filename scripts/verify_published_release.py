#!/usr/bin/env python3
"""Verify a published xdna-npu-toolkit release (#212).

Usage:
    python scripts/verify_published_release.py 0.1.0 [--repo OWNER/REPO]
    python scripts/verify_published_release.py 0.1.0 --with-engine --skip-install

Checks, in order:
  1. PyPI JSON metadata for the version (wheel + sdist + sha256 digests);
  2. GitHub Release tag, expected assets and SHA256SUMS/digests;
  3. GHCR immutable version tags for xdna-npu-stack and xdna-embed digests;
  4. a clean-venv install of ``xdna-npu-toolkit==VERSION`` (``[serve]`` with
     --with-engine) and its console scripts' ``--version`` output.

Run from `.github/workflows/post-release.yml` on `release: published`; unit
tests inject fake fetchers/runners so no network or wheel install is needed in
the normal test suite.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_REPO = "tibrezus/xdna-npu-toolkit"
PYPI_URL = "https://pypi.org/pypi/xdna-npu-toolkit/{version}/json"
GITHUB_RELEASE_URL = "https://api.github.com/repos/{repo}/releases/tags/v{version}"
GHCR_TOKEN_URL = (
    "https://ghcr.io/token?scope=repository:{owner}/{image}:pull&service=ghcr.io")
GHCR_TAG_URL = "https://ghcr.io/v2/{owner}/{image}/tags/{version}"
DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
SUMS_RE = re.compile(r"^([0-9a-f]{64})\s+\*?(\S+)$")
GHCR_IMAGES = ("xdna-npu-stack", "xdna-embed")


def fetch_url(url: str, headers: dict | None = None, timeout: int = 60):
    """Default fetcher: (status, lowercase-headers, text-body)."""
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return (resp.status, {k.lower(): v for k, v in resp.headers.items()},
                    resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return (exc.code, {k.lower(): v for k, v in exc.headers.items()}, "")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return (0, {}, f"network error: {exc}")


def expected_assets(version: str) -> list[str]:
    return [
        f"xdna_npu_toolkit-{version}-py3-none-any.whl",
        f"xdna_npu_toolkit-{version}.tar.gz",
        f"xdna-npu-toolkit_{version}_all.deb",
        "SHA256SUMS",
    ]


def parse_sha256sums(text: str) -> tuple[dict, list[str]]:
    sums: dict[str, str] = {}
    problems: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        m = SUMS_RE.match(line.strip())
        if not m:
            problems.append(f"malformed SHA256SUMS line: {line!r}")
            continue
        digest, name = m.groups()
        sums[name] = digest
    return sums, problems


def check_pypi(version: str, fetch=fetch_url) -> list[str]:
    status, _headers, body = fetch(PYPI_URL.format(version=version))
    if status != 200:
        return [f"PyPI JSON for {version} returned HTTP {status}: {body[:200]}"]
    try:
        data = json.loads(body)
    except ValueError as exc:
        return [f"PyPI JSON for {version} is invalid: {exc}"]
    problems = []
    if data.get("info", {}).get("version") != version:
        problems.append(
            f"PyPI info.version is {data.get('info', {}).get('version')!r}, expected {version!r}")
    files = {item.get("filename"): item for item in data.get("urls", [])}
    for name in expected_assets(version)[:2]:  # wheel + sdist
        if name not in files:
            problems.append(f"PyPI file missing: {name}")
            continue
        digest = files[name].get("digests", {}).get("sha256")
        if not (isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)):
            problems.append(f"PyPI file {name} has no sha256 digest")
    return problems


def check_github_assets(version: str, repo: str = DEFAULT_REPO,
                        fetch=fetch_url) -> list[str]:
    status, _headers, body = fetch(
        GITHUB_RELEASE_URL.format(repo=repo, version=version),
        {"Accept": "application/vnd.github+json"})
    if status != 200:
        return [f"GitHub Release v{version} returned HTTP {status}: {body[:200]}"]
    try:
        data = json.loads(body)
    except ValueError as exc:
        return [f"GitHub Release JSON is invalid: {exc}"]
    problems = []
    if data.get("tag_name") != f"v{version}":
        problems.append(
            f"GitHub Release tag_name is {data.get('tag_name')!r}, expected v{version!r}")
    assets = {asset.get("name"): asset for asset in data.get("assets", [])}
    for name in expected_assets(version):
        if name not in assets:
            problems.append(f"GitHub Release asset missing: {name}")
    sums_asset = assets.get("SHA256SUMS")
    if sums_asset is not None:
        url = sums_asset.get("browser_download_url")
        if not url:
            problems.append("SHA256SUMS asset has no browser_download_url")
        else:
            status, _headers, text = fetch(url)
            if status != 200:
                problems.append(f"SHA256SUMS download returned HTTP {status}")
            else:
                sums, sum_problems = parse_sha256sums(text)
                problems.extend(sum_problems)
                for name in expected_assets(version):
                    if name == "SHA256SUMS":
                        continue
                    if name not in sums:
                        problems.append(f"SHA256SUMS does not list {name}")
                        continue
                    asset = assets.get(name, {})
                    digest = asset.get("digest")
                    if isinstance(digest, str) and digest.startswith("sha256:"):
                        if digest.split(":", 1)[1] != sums[name]:
                            problems.append(
                                f"SHA256SUMS digest disagrees with GitHub asset digest for {name}")
    return problems


def check_ghcr(version: str, owner: str, fetch=fetch_url) -> list[str]:
    problems = []
    for image in GHCR_IMAGES:
        status, _h, body = fetch(
            GHCR_TOKEN_URL.format(owner=owner, image=image))
        if status != 200:
            problems.append(f"GHCR token for {image} returned HTTP {status}: {body[:160]}")
            continue
        try:
            token = json.loads(body).get("token")
        except ValueError:
            token = None
        if not token:
            problems.append(f"GHCR token response for {image} has no token")
            continue
        status, headers, body = fetch(
            GHCR_TAG_URL.format(owner=owner, image=image, version=version),
            {"Authorization": f"Bearer {token}",
             "Accept": "application/vnd.oci.image.index.v1+json, "
                       "application/vnd.docker.distribution.manifest.v2+json"})
        if status != 200:
            problems.append(
                f"GHCR tag {owner}/{image}:{version} returned HTTP {status}: {body[:160]}")
            continue
        digest = headers.get("docker-content-digest", "")
        if not DIGEST_RE.match(digest):
            problems.append(
                f"GHCR tag {owner}/{image}:{version} has no sha256 Docker-Content-Digest "
                f"(got {digest!r})")
    return problems


def install_spec(version: str, with_engine: bool = False) -> str:
    return f"xdna-npu-toolkit=={version}" + ("[serve]" if with_engine else "")


def clean_install_commands(version: str, venv_dir: Path,
                           python: str = sys.executable,
                           with_engine: bool = False) -> list[list[str]]:
    vpy = str(Path(venv_dir) / "bin" / "python")
    bin_dir = Path(venv_dir) / "bin"
    cmds = [
        [python, "-m", "venv", str(venv_dir)],
        [vpy, "-m", "pip", "install", "--upgrade", "pip"],
        [vpy, "-m", "pip", "install", "--no-cache-dir",
         install_spec(version, with_engine)],
        [str(bin_dir / "xdna"), "--version"],
        [str(bin_dir / "xdna-npu"), "--version"],
    ]
    if with_engine:
        cmds.append([str(bin_dir / "xdna-embed"), "--version"])
    return cmds


def check_clean_install(version: str, with_engine: bool = False,
                        python: str = sys.executable,
                        runner=None) -> list[str]:
    problems = []
    with tempfile.TemporaryDirectory(prefix="xdna-post-release-") as tmp:
        venv_dir = Path(tmp) / "venv"
        for cmd in clean_install_commands(version, venv_dir, python, with_engine):
            try:
                if runner is None:
                    proc = subprocess.run(  # noqa: S603 -- fixed argv built from this script's literal commands + the publish version argument; no shell, no attacker-fed argv
                        cmd, capture_output=True, text=True, timeout=1800)
                else:
                    proc = runner(cmd)
            except (OSError, subprocess.SubprocessError) as exc:
                problems.append(f"clean install command failed to start: {' '.join(cmd)}: {exc}")
                break
            if proc.returncode != 0:
                problems.append(
                    f"clean install command failed ({proc.returncode}): {' '.join(cmd)}: "
                    f"{(proc.stderr or '')[-500:]}")
                break
            if cmd[0].endswith("xdna") and "--version" in cmd:
                if version not in (proc.stdout or ""):
                    problems.append(
                        f"{Path(cmd[0]).name} --version printed {proc.stdout!r}, expected {version}")
    return problems


def verify_published(version: str, repo: str = DEFAULT_REPO,
                     owner: str | None = None, with_engine: bool = False,
                     skip_install: bool = False, fetch=fetch_url,
                     runner=None) -> list[str]:
    version = version.lstrip("v")
    owner = owner or repo.split("/", 1)[0]
    problems = []
    problems.extend(check_pypi(version, fetch))
    problems.extend(check_github_assets(version, repo, fetch))
    problems.extend(check_ghcr(version, owner, fetch))
    if not skip_install:
        problems.extend(check_clean_install(version, with_engine=with_engine,
                                            runner=runner))
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", help="release version, e.g. 0.1.0 or v0.1.0")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--owner", help="GitHub owner for GHCR (default: repo owner)")
    parser.add_argument("--with-engine", action="store_true",
                        help="also clean-install the [serve] extra")
    parser.add_argument("--skip-install", action="store_true",
                        help="metadata-only check (skip the clean-venv pip install)")
    args = parser.parse_args(argv)
    version = args.version.lstrip("v")
    problems = verify_published(
        version, repo=args.repo, owner=args.owner,
        with_engine=args.with_engine, skip_install=args.skip_install)
    if problems:
        for problem in problems:
            print(f"post-release check: {problem}", file=sys.stderr)
        return 1
    print(f"published release {version} verified (PyPI, GitHub assets, GHCR, clean install)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
