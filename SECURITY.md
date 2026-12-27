# Security policy

## Supported versions

The `0.1.x` release line receives security fixes. Older or unreleased commits
are not supported; upgrade to the latest `v0.1.x` release (`xdna --version`).

## Reporting a vulnerability

Please report security issues **privately** through GitHub's
[private vulnerability reporting](https://github.com/tibrezus/xdna-npu-toolkit/security/advisories/new)
(Security → Report a vulnerability). Do **not** open a public issue for a
vulnerability, and do not include secrets in logs or diagnostics bundles.

Include the affected version (`xdna --version`), reproduction steps, impact,
and any suggested fix. The redacted support bundle from
`xdna diagnostics --output diagnostics.json` is useful for environment context;
review it before sending (it redacts home, username, hostname and
credential-shaped values).

We aim to acknowledge a report within 7 days and publish a coordinated fix and
advisory for confirmed issues.

## Supply-chain controls

- **Release provenance**: releases are built only from `v*.*.*` tags by
  `.github/workflows/release.yml`; wheels/sdist/`.deb`/`SHA256SUMS` carry SLSA
  build provenance (`gh attestation verify`), PyPI publishes with Trusted
  Publishing + PEP 740 attestations, and GHCR images carry OCI provenance and
  SBOMs with immutable version and digest references.
- **Clean install before publish**: the release workflow installs the built
  wheel in clean environments across supported Python versions (diagnostics and
  `[serve]` extras) and smoke-tests the published container images before the
  GitHub Release is created.
- **Dependency updates**: `.github/dependabot.yml` checks pip, GitHub Actions
  and Docker dependencies weekly.
- **Vulnerability scanning**: `.github/workflows/security.yml` runs every
  Monday at 03:17 UTC (and on `workflow_dispatch`):
  - `pip-audit` audits the installed `[serve]` dependency set;
  - Trivy scans the published `xdna-npu-stack` and `xdna-embed` images for
    HIGH/CRITICAL vulnerabilities.
- **Post-release verification**: `.github/workflows/post-release.yml` runs
  `scripts/verify_published_release.py` on published releases, covering PyPI
  install in a clean venv, GitHub Release assets/checksums and GHCR digests.
- **Runtime isolation**: published images run as non-root UID 65534, use a
  writable cache volume, and the systemd presets apply hardening directives
  (`NoNewPrivileges`, `ProtectSystem=strict`, device allow-list, memlock limit).

## Dependency and container notes

The NPU-stack container pins `xrt 2.21.75-2` + `xrt-plugin-amdxdna 2.21.75-2`
deliberately as an ABI-matched pair (a newer build with the same version
string is not equivalent). Do not report the pinned version itself as an
outdated dependency; report an actual vulnerability or a broken ABI match.
