"""#212: scheduled security scanning, Dependabot, governance docs and post-release verification."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]
SECURITY_WF = ROOT / ".github" / "workflows" / "security.yml"
POST_RELEASE_WF = ROOT / ".github" / "workflows" / "post-release.yml"
DEPENDABOT = ROOT / ".github" / "dependabot.yml"
sys.path.insert(0, str(ROOT / "scripts"))
import verify_published_release as vpr  # noqa: E402 -- needs the path insert above

ACTION_PINS = {
    "actions/checkout": (
        "3d3c42e5aac5ba805825da76410c181273ba90b1", "v7.0.1"),
    "actions/setup-python": (
        "6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", "v7.1.0"),
    "aquasecurity/trivy-action": (
        "ed142fd0673e97e23eac54620cfb913e5ce36c25", "v0.36.0"),
}


def _wf(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _trigger(wf: dict):
    return wf.get("on", wf.get(True))


def _run_text(job: dict) -> str:
    return "\n".join(step.get("run", "") for step in job["steps"])


def test_security_workflow_schedule_pip_audit_and_trivy_image_scan():
    wf = _wf(SECURITY_WF)
    trig = _trigger(wf)
    assert trig["schedule"] == [{"cron": "17 3 * * 1"}]
    assert "workflow_dispatch" in trig
    assert wf["permissions"] == {}
    jobs = wf["jobs"]
    assert set(jobs) == {"pip-audit", "image-scan"}
    for job in jobs.values():
        assert job["runs-on"] == "ubuntu-latest"
        assert job.get("timeout-minutes")
    assert jobs["pip-audit"]["permissions"] == {"contents": "read"}
    assert jobs["image-scan"]["permissions"] == {
        "contents": "read", "packages": "read"}
    audit_run = _run_text(jobs["pip-audit"])
    for needle in ("pip install --upgrade pip pip-audit",
                   'pip install --upgrade ".[serve]"',
                   "pip-audit --strict --progress-spinner off"):
        assert needle in audit_run, needle
    assert "secrets." not in yaml.safe_dump(jobs["pip-audit"])
    matrix = jobs["image-scan"]["strategy"]["matrix"]["image"]
    assert matrix == ["xdna-npu-stack", "xdna-embed"]
    scan = [s for s in jobs["image-scan"]["steps"]
            if s.get("uses", "").startswith("aquasecurity/trivy-action@")]
    assert len(scan) == 1
    with_ = scan[0]["with"]
    assert "xdna-npu-stack" not in str(with_) or "matrix.image" in str(with_)
    assert "${{ matrix.image }}" in with_["image-ref"]
    assert with_["exit-code"] == "1"
    assert with_["severity"] == "HIGH,CRITICAL"
    assert with_["ignore-unfixed"] is True
    assert "docker login ghcr.io" in _run_text(jobs["image-scan"])


def test_workflow_actions_are_sha_pinned_with_version_comments():
    pat = re.compile(
        r"^\s*uses:\s+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)@([0-9a-f]{40})"
        r"\s+#\s+(v\d+\.\d+\.\d+)\s*$")
    for path in (SECURITY_WF, POST_RELEASE_WF):
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines()
                 if re.match(r"^\s*uses:", ln)]
        assert lines, path
        for line in lines:
            m = pat.match(line)
            assert m, f"{path.name}: not SHA-pinned with version comment: {line}"
            repo, sha, version = m.groups()
            assert ACTION_PINS.get(repo) == (sha, version), (
                path.name, repo, (sha, version))


def test_post_release_workflow_verifies_published_artifacts():
    wf = _wf(POST_RELEASE_WF)
    trig = _trigger(wf)
    assert trig["release"] == {"types": ["published"]}
    assert "workflow_dispatch" in trig
    assert trig["workflow_dispatch"]["inputs"]["tag"]["required"] is True
    assert wf["permissions"] == {}
    job = wf["jobs"]["verify-published"]
    assert wf["jobs"].keys() == {"verify-published"}
    assert job["permissions"] == {"contents": "read", "packages": "read"}
    assert job["runs-on"] == "ubuntu-latest"
    run = _run_text(job)
    assert "scripts/verify_published_release.py" in run
    assert '"${TAG#v}"' in run and "--with-engine" in run
    checkouts = [s for s in job["steps"]
                 if s.get("uses", "").startswith("actions/checkout@")]
    assert checkouts and checkouts[0]["with"]["persist-credentials"] is False


def test_dependabot_updates_and_governance_docs_are_linked():
    dep = yaml.safe_load(DEPENDABOT.read_text(encoding="utf-8"))
    assert dep["version"] == 2
    ecosystems = {u["package-ecosystem"] for u in dep["updates"]}
    assert {"pip", "github-actions", "docker"} <= ecosystems
    assert all(u["schedule"]["interval"] == "weekly" for u in dep["updates"])
    dirs = {(u["package-ecosystem"], u["directory"]) for u in dep["updates"]}
    assert ("pip", "/") in dirs and ("github-actions", "/") in dirs
    assert ("docker", "/containers/npu-stack") in dirs
    security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    for needle in ("private vulnerability reporting", "0.1.x",
                   ".github/workflows/security.yml", "Monday at 03:17 UTC",
                   "pip-audit", "Trivy", "dependabot.yml", "weekly",
                   ".github/workflows/post-release.yml",
                   "scripts/verify_published_release.py"):
        assert needle in security, needle
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in ("CHANGELOG.md", "SECURITY.md", "CONTRIBUTING.md"):
        assert name in readme, name
        assert (ROOT / name).is_file(), name
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [0.1.0]" in changelog and "## [Unreleased]" in changelog
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    for needle in ("issue → branch → green CI → merged PR",
                   "python -m pytest -q tests", "ruff check xdna_npu tests",
                   "scripts/check_doc_citations.py", "CONTEXT.md",
                   "RELEASING.md", "SECURITY.md"):
        assert needle in contributing, needle


def _good_fetch(version="0.1.0"):
    wheel = f"xdna_npu_toolkit-{version}-py3-none-any.whl"
    sdist = f"xdna_npu_toolkit-{version}.tar.gz"
    deb = f"xdna-npu-toolkit_{version}_all.deb"
    wheel_sha = "a" * 64
    sdist_sha = "b" * 64
    deb_sha = "d" * 64
    sums_url = "https://example.invalid/SUM_URL"
    data = {
        vpr.PYPI_URL.format(version=version): (200, {}, json.dumps({
            "info": {"version": version},
            "urls": [
                {"filename": wheel, "digests": {"sha256": wheel_sha}},
                {"filename": sdist, "digests": {"sha256": sdist_sha}},
            ]})),
        vpr.GITHUB_RELEASE_URL.format(repo=vpr.DEFAULT_REPO, version=version): (
            200, {}, json.dumps({
                "tag_name": f"v{version}",
                "assets": [
                    {"name": wheel, "digest": f"sha256:{wheel_sha}"},
                    {"name": sdist, "digest": f"sha256:{sdist_sha}"},
                    {"name": deb, "digest": f"sha256:{deb_sha}"},
                    {"name": "SHA256SUMS",
                     "browser_download_url": sums_url},
                ]})),
        sums_url: (200, {}, (
            f"{wheel_sha}  {wheel}\n{sdist_sha}  {sdist}\n{deb_sha}  {deb}\n")),
        vpr.GHCR_TOKEN_URL.format(owner="tibrezus", image="xdna-npu-stack"):
            (200, {}, json.dumps({"token": "tok-stack"})),
        vpr.GHCR_TOKEN_URL.format(owner="tibrezus", image="xdna-embed"):
            (200, {}, json.dumps({"token": "tok-embed"})),
        vpr.GHCR_TAG_URL.format(owner="tibrezus", image="xdna-npu-stack",
                                version=version):
            (200, {"docker-content-digest": "sha256:" + "c" * 64}, "{}"),
        vpr.GHCR_TAG_URL.format(owner="tibrezus", image="xdna-embed",
                                version=version):
            (200, {"docker-content-digest": "sha256:" + "e" * 64}, "{}"),
    }
    calls = []

    def fetch(url, headers=None):
        calls.append((url, headers))
        return data[url]
    return fetch, data, calls


def test_verify_published_release_happy_path_checks_all_three_surfaces():
    fetch, _data, calls = _good_fetch()
    assert vpr.check_pypi("0.1.0", fetch) == []
    assert vpr.check_github_assets("0.1.0", vpr.DEFAULT_REPO, fetch) == []
    assert vpr.check_ghcr("0.1.0", "tibrezus", fetch) == []
    assert vpr.verify_published("v0.1.0", fetch=fetch, skip_install=True) == []
    assert any("pypi.org" in url for url, _ in calls)
    assert any("api.github.com" in url for url, _ in calls)
    assert any("ghcr.io/v2" in url for url, _ in calls)
    tag_calls = [(u, h) for u, h in calls if "ghcr.io/v2" in u]
    assert all(h["Authorization"].startswith("Bearer tok-") for _, h in tag_calls)


def test_verify_published_release_reports_every_missing_or_bad_artifact():
    fetch, data, _calls = _good_fetch()
    data[vpr.PYPI_URL.format(version="0.1.0")] = (404, {}, "")
    assert any("PyPI JSON" in p for p in vpr.check_pypi("0.1.0", fetch))
    data[vpr.PYPI_URL.format(version="0.1.0")] = (
        200, {}, json.dumps({"info": {"version": "9.9.9"}, "urls": []}))
    probs = vpr.check_pypi("0.1.0", fetch)
    assert any("info.version" in p for p in probs)
    assert any("file missing" in p for p in probs)
    fetch2, data2, _ = _good_fetch()
    data2[vpr.GITHUB_RELEASE_URL.format(repo=vpr.DEFAULT_REPO, version="0.1.0")] = (
        200, {}, json.dumps({"tag_name": "v0.1.0", "assets": []}))
    probs = vpr.check_github_assets("0.1.0", vpr.DEFAULT_REPO, fetch2)
    assert any("asset missing" in p for p in probs)
    fetch3, data3, _ = _good_fetch()
    data3["https://example.invalid/SUM_URL"] = (200, {}, "not a valid line\n")
    probs = vpr.check_github_assets("0.1.0", vpr.DEFAULT_REPO, fetch3)
    assert any("malformed SHA256SUMS" in p for p in probs)
    fetch4, data4, _ = _good_fetch()
    key = vpr.GHCR_TAG_URL.format(owner="tibrezus", image="xdna-embed",
                                  version="0.1.0")
    data4[key] = (200, {}, "{}")
    probs = vpr.check_ghcr("0.1.0", "tibrezus", fetch4)
    assert any("Docker-Content-Digest" in p for p in probs)
    data4[vpr.GHCR_TOKEN_URL.format(owner="tibrezus", image="xdna-embed")] = (
        500, {}, "")
    probs = vpr.check_ghcr("0.1.0", "tibrezus", fetch4)
    assert any("GHCR token" in p for p in probs)


def test_clean_install_commands_and_failure_reporting():
    cmds = vpr.clean_install_commands(
        "0.1.0", Path("/tmp/venv"), python="python3", with_engine=True)
    flat = [" ".join(c) for c in cmds]
    assert flat[0] == "python3 -m venv /tmp/venv"
    assert any("pip install --no-cache-dir xdna-npu-toolkit==0.1.0[serve]" in c
               for c in flat)
    assert any(c.endswith("/bin/xdna --version") for c in flat)
    assert any(c.endswith("/bin/xdna-npu --version") for c in flat)
    assert any(c.endswith("/bin/xdna-embed --version") for c in flat)
    assert vpr.install_spec("0.1.0") == "xdna-npu-toolkit==0.1.0"

    def good_runner(cmd):
        if cmd[0].endswith("xdna"):
            return SimpleNamespace(returncode=0, stdout="xdna 0.1.0\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    assert vpr.check_clean_install("0.1.0", with_engine=True, python="py",
                                   runner=good_runner) == []

    def bad_runner(cmd):
        if "install" in cmd and "--no-cache-dir" in cmd:
            return SimpleNamespace(returncode=1, stdout="", stderr="pip failed")
        if cmd[0].endswith("xdna"):
            return SimpleNamespace(returncode=0, stdout="xdna 9.9.9\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    probs = vpr.check_clean_install("0.1.0", python="py", runner=bad_runner)
    assert any("clean install command failed" in p for p in probs)


def test_verify_published_release_cli_reports_success_and_failure(monkeypatch, capsys):
    monkeypatch.setattr(vpr, "verify_published", lambda *a, **k: [])
    assert vpr.main(["0.1.0", "--skip-install"]) == 0
    assert "verified" in capsys.readouterr().out
    monkeypatch.setattr(vpr, "verify_published", lambda *a, **k: ["broken"])
    assert vpr.main(["v0.1.0", "--skip-install"]) == 1
    assert "post-release check: broken" in capsys.readouterr().err
