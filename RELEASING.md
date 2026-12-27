# Releasing xdna-npu-toolkit

This document (`RELEASING.md`) is the release runbook. Releases are
**tag-driven** and fully built/published by
[`.github/workflows/release.yml`](.github/workflows/release.yml). No release
artifact is built from a developer machine, and no long-lived PyPI token is
used.

## Versioning and the single version home

The version lives in **one place**: `xdna_npu/__init__.py`'s `__version__`
(re-exported by `engine/__init__.py`). `pyproject.toml` derives its version
from that attribute (`dynamic = ["version"]`, `version = {attr =
"xdna_npu.__version__"}`), and `tests/test_single_source.py` pins the
packaging metadata to it. Release tags match `v*.*.*` in the PEP 440 release
form `vMAJOR.MINOR.PATCH` (e.g. `v0.1.0`) and must equal `v` + `__version__`
exactly.

A version bump is a normal PR that changes:

- `xdna_npu/__init__.py` (`__version__`),
- `packaging/aur/PKGBUILD` (`pkgver`, pinned to the version by
  `tests/test_packaging_artifacts.py`),
- any user-facing docs that quote the version, if any.

Merge that PR only when CI is green. Tags are created **on the merged commit on
`main`**, never on a feature branch or an unmerged commit.

## Release workflow (what a tag push runs)

1. **Validate** — `scripts/verify_release.py "$TAG"` requires the tag to match
   `v<xdna_npu.__version__>`, pyproject to derive its version from that
   single home, and `CHANGELOG.md` to carry a `## [<version>]` release-notes
   section. The tag commit must be an ancestor of `origin/main`
   (`git merge-base --is-ancestor HEAD FETCH_HEAD`).
   The `clean-install` matrix then installs the built wheel in clean venvs on
   the supported Python range (diagnostics on 3.9–3.13, `[serve]` extras on
   3.9/3.12/3.13) before PyPI publishing; `smoke-containers` boots the
   published serving image and checks `/health` before the GitHub Release is
   created.
2. **Build once, verify, attest** — `python -m build` creates the sdist and
   wheel; `twine check --strict` validates metadata/README; a clean venv
   installs the wheel and smokes `xdna-npu --version` / `xdna-npu --help`; the
   stdlib `.deb` builder produces `xdna-npu-toolkit_<version>_all.deb`;
   `SHA256SUMS` covers every release file and is verified with `sha256sum -c`;
   `actions/attest-build-provenance` stores SLSA build provenance for the
   release files. The artifacts are uploaded once and fanned out.
3. **PyPI** — `publish-pypi` downloads only the wheel/sdist and uploads via
   **Trusted Publishing** (`pypa/gh-action-pypi-publish`, OIDC `id-token:
   write`, `environment: pypi`, no API token), with `verify-metadata: true`
   and PEP 740 attestations (`attestations: true`).
4. **GitHub Release** — attaches the sdist, wheel, `.deb` and `SHA256SUMS` to
   the tag's release with auto-generated notes (`gh release create
   --generate-notes --verify-tag`). Re-runs upload with `--clobber`.
5. **Containers (GHCR)** — publishes three images with OCI labels, provenance
   (`provenance: mode=max`) and SBOM (`sbom: true`):
   - `ghcr.io/<owner>/xdna-npu-cli` from `containers/cli/Dockerfile`
     (semantic tags `X.Y.Z`, `X.Y` plus `latest`);
   - `ghcr.io/<owner>/xdna-npu-stack` (`--target runtime`) and
     `ghcr.io/<owner>/xdna-embed` (`--target serve`) from the pinned
     `containers/npu-stack/Dockerfile`, tagged with the immutable `X.Y.Z`
     version and commit-SHA tag only (no floating `latest`). Each runtime image
     is smoke-tested **by digest** (both console scripts, non-root UID 65534,
     and for the serving image the healthcheck/port contract), and the
     `image-digest-<image>` artifacts plus the job summary record the immutable
     `ghcr.io/...@sha256:<digest>` references.

The workflow has no `pull_request` trigger, top-level permissions are `{}`,
each job declares only the permissions it needs, a `concurrency` group prevents
overlapping releases (`cancel-in-progress: false`), and every `uses:` is
pinned to a full commit SHA (version in the trailing comment).

## One-time repository setup

These are repository/PyPI settings, not files in this repo:

1. **PyPI Trusted Publisher** — on PyPI, add a *pending* (first release) or
   normal trusted publisher for project `xdna-npu-toolkit`:
   - Owner: `tibrezus`
   - Repository: `xdna-npu-toolkit`
   - Workflow filename: `release.yml`
   - Environment: `pypi`

   Do not create a PyPI API token; the workflow authenticates with OIDC.
2. **GitHub environment `pypi`** — create it in repository Settings →
   Environments. Restrict deployment to the tag pattern `v*` (or require a
   reviewer) so a release needs an explicit approval. The environment name
   must stay `pypi` to match the PyPI trusted publisher.
3. **Tag protection** — protect `v*` tags with a repository ruleset so only
   maintainers can create release tags. Signed tags (`git tag -s`) are
   recommended. Keep `main` protected with the required CI checks.
4. **GHCR** — the workflow uses `GITHUB_TOKEN` (`packages: write`). After the
   first release, link the `xdna-npu-cli`, `xdna-npu-stack` and `xdna-embed`
   packages to this repository and set their visibility to public (or leave
   private for internal use).
5. **Scheduled security checks** — `.github/workflows/security.yml` runs
   `pip-audit` and Trivy image scans every Monday at 03:17 UTC (and on
   `workflow_dispatch`); `.github/dependabot.yml` opens weekly dependency PRs.
   Documented in [`SECURITY.md`](SECURITY.md).

## Cutting a release

```bash
# after the version-bump PR is merged and CI is green on main
git checkout main
git pull --ff-only
git tag -s v0.1.0 -m "xdna-npu-toolkit 0.1.0"
git push origin v0.1.0
```

Watch the **release** workflow in the Actions tab. It publishes to PyPI, then
creates the GitHub Release and pushes the GHCR image. If a job fails before
publishing, fix the cause and re-run the failed job (or delete and re-push an
unpublished tag). **Never re-tag or overwrite a version already published to
PyPI** — PyPI versions are immutable; fix forward with a new patch version.

## Verifying a release

```bash
# GitHub Release assets + checksums
gh release download v0.1.0 --repo tibrezus/xdna-npu-toolkit \
  --pattern 'SHA256SUMS' --pattern '*.whl' --pattern '*.tar.gz' --pattern '*.deb'
sha256sum -c SHA256SUMS

# SLSA build provenance (stored in this repository)
gh attestation verify xdna_npu_toolkit-0.1.0-py3-none-any.whl \
  --repo tibrezus/xdna-npu-toolkit

# PyPI install (PyPI publishes the PEP 740 attestation beside each file)
python -m pip install --upgrade 'xdna-npu-toolkit==0.1.0'
xdna-npu --version

# Post-release verification (also run by .github/workflows/post-release.yml
# on release: published): PyPI clean install, GitHub assets + SHA256SUMS and
# GHCR immutable tag digests.
python scripts/verify_published_release.py 0.1.0 --with-engine

# GHCR images (OCI provenance/SBOM attestations are attached to the image index)
docker pull ghcr.io/tibrezus/xdna-npu-cli:0.1.0
docker run --rm ghcr.io/tibrezus/xdna-npu-cli:0.1.0 --version
docker buildx imagetools inspect ghcr.io/tibrezus/xdna-npu-cli:0.1.0

# runtime/serving images: immutable version tag + the digest printed in the
# release job summary / image-digest-<image> artifact (production default)
docker pull ghcr.io/tibrezus/xdna-npu-stack:0.1.0
docker pull ghcr.io/tibrezus/xdna-embed:0.1.0
docker run --rm ghcr.io/tibrezus/xdna-npu-stack:0.1.0 xdna-npu --version
docker run --rm ghcr.io/tibrezus/xdna-embed:0.1.0 xdna-embed --version
docker buildx imagetools inspect ghcr.io/tibrezus/xdna-embed:0.1.0
# pin by digest in deployments, e.g. ghcr.io/tibrezus/xdna-embed@sha256:<digest>
```

## Rollback / yank

- **PyPI**: "Yank" the file on the project's release page; consumers can still
  install the pinned version if they already depend on it, but resolution
  avoids it. You cannot delete/replace a published version; release a new
  patch.
- **GitHub Release**: mark it as a pre-release or delete the release entry;
  do not rewrite the git tag that CI already built from.
- **GHCR**: the immutable version tag (`X.Y.Z`) points at the published digest;
  `latest` / `X.Y` move only on the next release. To withdraw an image, delete
  the package version in GitHub Packages and release a patch.

## AUR

The release workflow does **not** push to the AUR (that needs personal SSH
credentials, which are intentionally not stored in this repository). Update
`packaging/aur/PKGBUILD` (`pkgver`, and `sha256sums` from the published tag
tarball at tagging time — `SKIP` until then; the committed `v0.1.0` entry
carries that release's published tarball checksum) and push the AUR package
manually after the GitHub Release exists.
