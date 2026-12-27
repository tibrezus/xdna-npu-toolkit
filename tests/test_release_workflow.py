"""#193: tag-driven release pipeline contract.

Device-free pins for `.github/workflows/release.yml`, `scripts/verify_release.py`
and `RELEASING.md`: tag-only trigger, tag/version/main-ancestry guard, build
once + attest, PyPI Trusted Publishing without tokens, GitHub Release assets,
GHCR image with provenance/SBOM, least-privilege permissions, and SHA-pinned
actions (checked against the exact pins, so a silent downgrade goes RED).
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"
sys.path.insert(0, str(ROOT / "scripts"))
import verify_release as vr  # noqa: E402 -- needs the path insert above

# Every action the release workflow may use, pinned to a commit SHA and the
# release tag recorded in the trailing comment. Bump both together.
EXPECTED_ACTIONS = {
    "actions/checkout": (
        "3d3c42e5aac5ba805825da76410c181273ba90b1", "v7.0.1"),
    "actions/setup-python": (
        "6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", "v7.1.0"),
    "actions/attest-build-provenance": (
        "4d101475d8b20a2381f78447822ac1eab6504dd8", "v4.2.2"),
    "actions/upload-artifact": (
        "cf430e030ddbb5b0abf93d22962f4752f3646cd9", "v7.0.2"),
    "actions/download-artifact": (
        "9000827ccba6bdab643e8b6fd33ac0654aef8333", "v8.0.2"),
    "pypa/gh-action-pypi-publish": (
        "7245906fb61fa33a13554f9d5fb856fe61758086", "v1.14.3"),
    "docker/setup-buildx-action": (
        "f87e5991a6d7451dcb8d9637bfbc97413f497069", "v4.4.1"),
    "docker/login-action": (
        "8aa5831fb8d48d8f76594c7ddde61ae58019f550", "v4.8.0"),
    "docker/metadata-action": (
        "dc802804100637a589fabce1cb79ff13a1411302", "v6.2.0"),
    "docker/build-push-action": (
        "c3c9e263c25d99ce0380d002d59b67737d91b0dc", "v7.4.0"),
}


def _wf() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _trigger(wf: dict):
    # PyYAML 1.1 parses the bare `on` key as boolean True.
    return wf.get("on", wf.get(True))


def _uses_steps(wf: dict):
    out = []
    for job in wf["jobs"].values():
        for step in job["steps"]:
            if "uses" in step:
                out.append((job, step))
    return out


def _run_text(job: dict) -> str:
    return "\n".join(step.get("run", "") for step in job["steps"])


def test_release_workflow_trigger_is_tag_only_and_least_privilege():
    wf = _wf()
    trig = _trigger(wf)
    assert set(trig) == {"push"}, (
        "release workflow must trigger ONLY on version tags (no "
        f"pull_request/workflow_dispatch): {trig}")
    assert trig["push"] == {"tags": ["v*.*.*"]}, trig
    assert wf["permissions"] == {}, (
        "top-level permissions must be empty; each job grants only what it needs")
    assert wf["concurrency"]["cancel-in-progress"] is False, (
        "releases must never cancel an in-flight publish")
    assert "release-" in wf["concurrency"]["group"]


def test_release_jobs_have_exact_least_privilege_permissions():
    jobs = _wf()["jobs"]
    assert set(jobs) == {"build", "clean-install", "publish-pypi",
                         "publish-github-release", "publish-container",
                         "publish-runtime", "smoke-containers"}
    assert jobs["build"]["permissions"] == {
        "contents": "read", "id-token": "write", "attestations": "write"}
    assert jobs["clean-install"]["permissions"] == {"contents": "read"}
    assert jobs["publish-pypi"]["permissions"] == {"id-token": "write"}
    assert jobs["publish-github-release"]["permissions"] == {"contents": "write"}
    assert jobs["publish-container"]["permissions"] == {
        "contents": "read", "packages": "write"}
    assert jobs["publish-runtime"]["permissions"] == {
        "contents": "read", "packages": "write"}
    assert jobs["smoke-containers"]["permissions"] == {
        "contents": "read", "packages": "read"}
    assert jobs["clean-install"]["needs"] == "build"
    assert jobs["publish-pypi"]["needs"] == ["build", "clean-install"]
    # GitHub Release and GHCR publish only after the PyPI upload succeeded, so
    # a failed PyPI job never leaves an announced release whose files are absent.
    for name in ("publish-container", "publish-runtime"):
        assert jobs[name]["needs"] == ["build", "publish-pypi"], (
            f"{name} must wait for build + publish-pypi")
    assert jobs["smoke-containers"]["needs"] == [
        "build", "publish-pypi", "publish-runtime"]
    assert jobs["publish-github-release"]["needs"] == [
        "build", "publish-pypi", "publish-runtime", "smoke-containers"]
    for name, job in jobs.items():
        assert job["runs-on"] == "ubuntu-latest", f"{name}: use isolated hosted runners"
        assert job.get("timeout-minutes"), f"{name}: missing timeout-minutes"


def test_release_actions_are_pinned_to_exact_commits_with_version_comments():
    text = WORKFLOW.read_text(encoding="utf-8")
    uses_lines = [ln for ln in text.splitlines() if re.match(r"^\s*uses:", ln)]
    assert uses_lines, "no uses: lines found"
    pat = re.compile(
        r"^\s*uses:\s+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)@([0-9a-f]{40})"
        r"\s+#\s+(v\d+\.\d+\.\d+)\s*$")
    problems = []
    for line in uses_lines:
        m = pat.match(line)
        if not m:
            problems.append(f"not SHA-pinned with a version comment: {line.strip()}")
            continue
        repo, sha, version = m.groups()
        want = EXPECTED_ACTIONS.get(repo)
        if want != (sha, version):
            problems.append(f"{repo} pin drifted: got {(sha, version)}, want {want}")
    assert not problems, "\n".join(problems)
    # every expected action is actually used at least once
    used = {pat.match(line).group(1) for line in uses_lines if pat.match(line)}
    assert used == set(EXPECTED_ACTIONS), (
        f"release workflow actions changed: unused {sorted(set(EXPECTED_ACTIONS) - used)}, "
        f"unknown {sorted(used - set(EXPECTED_ACTIONS))}")
    assert "uses: actions/attest-build-provenance@" in text


def test_build_job_validates_tag_main_ancestry_builds_once_and_attests():
    job = _wf()["jobs"]["build"]
    run = _run_text(job)
    for needle in (
        'python scripts/verify_release.py "$TAG"',
        "git fetch --no-tags origin main",
        "git merge-base --is-ancestor HEAD FETCH_HEAD",
        "python -m pip install --upgrade build twine",
        "python -m build --outdir dist",
        'test -f "dist/xdna_npu_toolkit-${version}-py3-none-any.whl"',
        'test -f "dist/xdna_npu_toolkit-${version}.tar.gz"',
        "python -m twine check --strict dist/*",
        'python packaging/deb/build_deb.py --root "$GITHUB_WORKSPACE" --out release',
        "SHA256SUMS",
        "sha256sum -c SHA256SUMS",
        "xdna-npu\" --version",
        "xdna-npu\" --help",
    ):
        assert needle in run, f"build job step missing {needle!r}"
    # checkout must fetch full history for ancestry and must not persist the token
    co = [s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@")][0]
    assert co["with"]["fetch-depth"] == 0
    assert co["with"]["persist-credentials"] is False
    # SLSA provenance attestation covers the release files
    att = [s for s in job["steps"]
           if s.get("uses", "").startswith("actions/attest-build-provenance@")]
    assert len(att) == 1
    assert att[0]["with"]["subject-path"] == "release/*"
    # artifacts uploaded once, consumed by the publish jobs
    uploads = {s["with"]["name"]: s["with"]["path"] for s in job["steps"]
               if s.get("uses", "").startswith("actions/upload-artifact@")}
    assert uploads == {"python-dist": "dist/*", "release-artifacts": "release/*"}
    for s in job["steps"]:
        if s.get("uses", "").startswith("actions/upload-artifact@"):
            assert s["with"]["if-no-files-found"] == "error"


def test_pypi_job_uses_trusted_publishing_with_no_tokens():
    job = _wf()["jobs"]["publish-pypi"]
    assert job["environment"] == {
        "name": "pypi", "url": "https://pypi.org/project/xdna-npu-toolkit/"}
    pub = [s for s in job["steps"]
           if s.get("uses", "").startswith("pypa/gh-action-pypi-publish@")]
    assert len(pub) == 1
    with_ = pub[0]["with"]
    assert with_["packages-dir"] == "dist/"
    assert with_["verify-metadata"] is True
    assert with_["attestations"] is True
    assert "password" not in with_ and "user" not in with_, (
        "Trusted Publishing must not pass PyPI credentials")
    dl = [s for s in job["steps"]
          if s.get("uses", "").startswith("actions/download-artifact@")]
    assert dl and dl[0]["with"]["name"] == "python-dist"
    # the PyPI job must not reference any token/secret/password; the GHCR job's
    # GITHUB_TOKEN is separate and allowed (scoped to packages: write there).
    job_yaml = yaml.safe_dump(job)
    for forbidden in ("secrets.", "password", "PYPI_TOKEN", "TWINE_PASSWORD",
                      "pypi-password"):
        assert forbidden not in job_yaml, (
            f"PyPI job carries a credential-shaped field: {forbidden}")
    text = WORKFLOW.read_text(encoding="utf-8")
    for forbidden in ("secrets.PYPI", "PYPI_TOKEN", "TWINE_PASSWORD",
                      "pypi-password"):
        assert forbidden not in text, (
            f"release workflow carries a PyPI credential: {forbidden}")


def test_github_release_job_publishes_assets_with_generated_notes():
    job = _wf()["jobs"]["publish-github-release"]
    dl = [s for s in job["steps"]
          if s.get("uses", "").startswith("actions/download-artifact@")]
    assert dl and dl[0]["with"]["name"] == "release-artifacts"
    run = _run_text(job)
    assert 'gh release create "$TAG" release/*' in run
    assert "--generate-notes" in run and "--verify-tag" in run
    assert 'gh release upload "$TAG" release/* --clobber' in run
    rel = [s for s in job["steps"] if "run" in s][0]
    assert rel["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert rel["env"]["GH_REPO"] == "${{ github.repository }}"


def test_container_job_pushes_semver_image_with_provenance_and_sbom():
    job = _wf()["jobs"]["publish-container"]
    steps = job["steps"]
    by_repo = {}
    for s in steps:
        if "uses" in s:
            by_repo.setdefault(s["uses"].split("@")[0], []).append(s)
    login = by_repo["docker/login-action"][0]["with"]
    assert login["registry"] == "ghcr.io"
    assert login["password"] == "${{ secrets.GITHUB_TOKEN }}"
    meta = by_repo["docker/metadata-action"][0]
    assert meta["with"]["images"] == "ghcr.io/${{ github.repository_owner }}/xdna-npu-cli"
    tags = meta["with"]["tags"]
    for needle in ("type=semver,pattern={{version}}",
                   "type=semver,pattern={{major}}.{{minor}}",
                   "type=raw,value=latest"):
        assert needle in tags, f"missing container tag rule {needle!r}"
    build = by_repo["docker/build-push-action"][0]["with"]
    assert build["context"] == "." and build["file"] == "containers/cli/Dockerfile"
    assert build["push"] is True
    assert build["provenance"] == "mode=max"
    assert build["sbom"] is True
    assert build["tags"] == "${{ steps.meta.outputs.tags }}"
    assert build["labels"] == "${{ steps.meta.outputs.labels }}"
    co = by_repo["actions/checkout"][0]
    assert co["with"]["persist-credentials"] is False


def test_runtime_images_matrix_pins_coordinates_tags_provenance_sbom_and_smoke():
    job = _wf()["jobs"]["publish-runtime"]
    strategy = job["strategy"]
    assert strategy["fail-fast"] is False
    images = {item["image"]: item for item in strategy["matrix"]["include"]}
    assert set(images) == {"xdna-npu-stack", "xdna-embed"}
    assert images["xdna-npu-stack"]["target"] == "runtime"
    assert images["xdna-embed"]["target"] == "serve"
    assert images["xdna-embed"]["healthcheck"] == "true"
    assert images["xdna-npu-stack"]["healthcheck"] == "false"
    steps = job["steps"]
    by_repo = {}
    for s in steps:
        if "uses" in s:
            by_repo.setdefault(s["uses"].split("@")[0], []).append(s)
    login = by_repo["docker/login-action"][0]["with"]
    assert login["registry"] == "ghcr.io"
    assert login["password"] == "${{ secrets.GITHUB_TOKEN }}"
    meta = by_repo["docker/metadata-action"][0]
    assert meta["with"]["images"] == (
        "ghcr.io/${{ github.repository_owner }}/${{ matrix.image }}")
    tags = meta["with"]["tags"]
    assert "type=semver,pattern={{version}}" in tags
    assert "type=sha,format=long" in tags
    assert "latest" not in tags, "runtime/serving images must not have a mutable default"
    labels = meta["with"]["labels"]
    for prefix in ("org.opencontainers.image.title=",
                   "org.opencontainers.image.description=",
                   "org.opencontainers.image.vendor="):
        assert prefix in labels, f"missing OCI label {prefix}"
    build = by_repo["docker/build-push-action"][0]
    assert build["id"] == "build"
    with_ = build["with"]
    assert with_["file"] == "containers/npu-stack/Dockerfile"
    assert with_["target"] == "${{ matrix.target }}"
    assert with_["push"] is True
    assert with_["provenance"] == "mode=max"
    assert with_["sbom"] is True
    assert with_["tags"] == "${{ steps.meta.outputs.tags }}"
    assert with_["labels"] == "${{ steps.meta.outputs.labels }}"
    run = _run_text(job)
    for needle in (
        'image="ghcr.io/${OWNER}/${IMAGE_NAME}@${DIGEST}"',
        'docker run --rm "$image" xdna-npu --version',
        'docker run --rm "$image" xdna-embed --version',
        'test "$(id -u)" = "65534"',
        '/health?deep=1',
        '8080/tcp',
        'image-digest-${IMAGE_NAME}.txt',
        'ghcr.io/${OWNER}/${IMAGE_NAME}@${DIGEST}',
    ):
        assert needle in run, f"publish-runtime smoke/digest step missing {needle!r}"
    uploads = [s for s in steps
               if s.get("uses", "").startswith("actions/upload-artifact@")]
    assert len(uploads) == 1
    assert uploads[0]["with"]["name"] == "image-digest-${{ matrix.image }}"
    assert uploads[0]["with"]["path"] == "image-digest-${{ matrix.image }}.txt"
    assert uploads[0]["with"]["if-no-files-found"] == "error"
    assert by_repo["actions/checkout"][0]["with"]["persist-credentials"] is False


def test_clean_install_matrix_covers_diagnostics_and_engine_extras():
    job = _wf()["jobs"]["clean-install"]
    matrix = job["strategy"]["matrix"]["include"]
    diagnostics = {item["python"] for item in matrix if item["extras"] == ""}
    engine = {item["python"] for item in matrix if item["extras"] == "[serve]"}
    assert diagnostics == {"3.9", "3.10", "3.11", "3.12", "3.13"}
    assert engine == {"3.9", "3.12", "3.13"}
    assert job["strategy"]["fail-fast"] is False
    downloads = [s for s in job["steps"]
                 if s.get("uses", "").startswith("actions/download-artifact@")]
    assert downloads and downloads[0]["with"]["name"] == "python-dist"
    assert any(s.get("uses", "").startswith("actions/setup-python@")
               for s in job["steps"])
    run = _run_text(job)
    for needle in (
        "python -m venv", "pip install --upgrade",
        "wheel=$(ls dist/*.whl)", "\"${wheel}${EXTRAS}\"",
        "xdna\" --version", "xdna-npu\" --version",
        "xdna\" diagnostics --output", "xdna-npu-diagnostics/1",
        "xdna-embed\" --version",
    ):
        assert needle in run, f"clean-install step missing {needle!r}"
    # the wheel artifact comes from build and no token/secret is referenced
    job_yaml = yaml.safe_dump(job)
    assert "secrets." not in job_yaml and "password" not in job_yaml


def test_container_startup_smoke_job_pulls_by_digest_and_checks_health():
    job = _wf()["jobs"]["smoke-containers"]
    dl = [s for s in job["steps"]
          if s.get("uses", "").startswith("actions/download-artifact@")]
    assert {s["with"]["name"] for s in dl} == {
        "image-digest-xdna-npu-stack", "image-digest-xdna-embed"}
    login = [s for s in job["steps"]
             if s.get("uses", "").startswith("docker/login-action@")]
    assert login and login[0]["with"]["registry"] == "ghcr.io"
    run = _run_text(job)
    for needle in (
        "stack_ref=$(cat stack/image-digest-xdna-npu-stack.txt)",
        "embed_ref=$(cat embed/image-digest-xdna-embed.txt)",
        'docker run --rm "$stack_ref" xdna-npu --version',
        'docker run --rm -d --name "$name"',
        "xdna-embed server -m minilm -b cpu --host 0.0.0.0 --port 8080",
        "curl -fsS http://127.0.0.1:18080/health",
        "if curl -fsS http://127.0.0.1:18080/health; then ok=1; break; fi",
        'test "$ok" = 1',
        "trap 'docker logs",
    ):
        assert needle in run, f"smoke-containers step missing {needle!r}"


def test_verify_release_accepts_the_current_version_on_the_repo():
    from xdna_npu import __version__
    assert vr.check_release(ROOT, f"v{__version__}") == []
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_release.py"),
         f"v{__version__}"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert "verified" in proc.stdout and __version__ in proc.stdout


def test_verify_release_rejects_tag_version_and_pyproject_drift(tmp_path):
    root = tmp_path
    (root / "xdna_npu").mkdir()
    (root / "xdna_npu" / "__init__.py").write_text(
        '__version__ = "0.1.0"\n', encoding="utf-8")
    (root / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [0.1.0] - 2026-12-26\n", encoding="utf-8")
    good_pyproject = (
        '[project]\nname = "xdna-npu-toolkit"\ndynamic = ["version"]\n\n'
        '[tool.setuptools.dynamic]\n'
        'version = {attr = "xdna_npu.__version__"}\n')
    (root / "pyproject.toml").write_text(good_pyproject, encoding="utf-8")
    assert vr.check_release(root, "v0.1.0") == []
    # tag mismatch
    probs = vr.check_release(root, "v0.1.1")
    assert any("does not match v'0.1.0'" in p or "does not match v0.1.0" in p
               for p in probs), probs
    # malformed tag and malformed version
    assert any("not vMAJOR.MINOR.PATCH" in p
               for p in vr.check_release(root, "0.1.0"))
    (root / "xdna_npu" / "__init__.py").write_text(
        '__version__ = "0.1"\n', encoding="utf-8")
    probs = vr.check_release(root, "v0.1")
    assert any("not vMAJOR.MINOR.PATCH" in p for p in probs)
    assert any("not MAJOR.MINOR.PATCH" in p for p in probs)
    # pyproject literal version (third copy)
    (root / "xdna_npu" / "__init__.py").write_text(
        '__version__ = "0.1.0"\n', encoding="utf-8")
    (root / "pyproject.toml").write_text(
        '[project]\nname = "x"\nversion = "0.1.0"\n'
        'dynamic = ["version"]\n\n'
        '[tool.setuptools.dynamic]\n'
        'version = {attr = "xdna_npu.__version__"}\n', encoding="utf-8")
    probs = vr.check_release(root, "v0.1.0")
    assert any("literal version line" in p for p in probs), probs
    # missing dynamic attr
    (root / "pyproject.toml").write_text(
        '[project]\nname = "x"\ndynamic = ["version"]\n\n'
        '[tool.setuptools.dynamic]\n'
        'version = {attr = "somewhere_else.__version__"}\n', encoding="utf-8")
    probs = vr.check_release(root, "v0.1.0")
    assert any("does not derive version" in p for p in probs), probs
    # missing __version__
    (root / "xdna_npu" / "__init__.py").write_text("# none\n", encoding="utf-8")
    assert any("cannot read __version__" in p
               for p in vr.check_release(root, "v0.1.0"))
    # CLI exit codes + messages
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_release.py"),
         "v9.9.9", "--root", str(root)],
        capture_output=True, text=True, timeout=30)
    assert proc.returncode == 1
    assert "release check:" in proc.stderr


def test_verify_release_requires_a_changelog_section_for_the_version(tmp_path):
    root = tmp_path
    (root / "xdna_npu").mkdir()
    (root / "xdna_npu" / "__init__.py").write_text(
        '__version__ = "0.1.0"\n', encoding="utf-8")
    (root / "pyproject.toml").write_text(
        '[project]\nname = "xdna-npu-toolkit"\ndynamic = ["version"]\n\n'
        '[tool.setuptools.dynamic]\n'
        'version = {attr = "xdna_npu.__version__"}\n', encoding="utf-8")
    probs = vr.check_release(root, "v0.1.0")
    assert any("CHANGELOG.md is missing" in p for p in probs), probs
    (root / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [0.1.0] - 2026-12-26\n", encoding="utf-8")
    assert vr.check_release(root, "v0.1.0") == []
    (root / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [0.2.0] - 2027-01-01\n", encoding="utf-8")
    probs = vr.check_release(root, "v0.1.0")
    assert any("no '## [0.1.0]' section" in p for p in probs), probs


def test_releasing_docs_cover_setup_procedure_verification_and_rollback():
    doc = (ROOT / "RELEASING.md").read_text(encoding="utf-8")
    for needle in (
        "Trusted Publisher", "release.yml", "environment", "pypi",
        "RELEASING.md", "git tag -s", "git push origin v0.1.0",
        "gh attestation verify", "SHA256SUMS", "ghcr.io",
        "gh release create", "Rollback", "Yank", "AUR",
        "version-bump PR", "never", "v*.*.*",
    ):
        assert needle.lower() in doc.lower(), f"RELEASING.md missing {needle!r}"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "RELEASING.md" in readme and ".github/workflows/release.yml" in readme
    # every action pinned in the workflow is mentioned/valid YAML
    assert yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
