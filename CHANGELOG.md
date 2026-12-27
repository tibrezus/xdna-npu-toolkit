# Changelog

All notable changes to `xdna-npu-toolkit` are recorded here. Releases are
tag-driven (`vMAJOR.MINOR.PATCH`); `scripts/verify_release.py` refuses a tag
without a matching `## [<version>]` section below.

## [Unreleased]

- Documentation: task-oriented quick starts, docs map, compatibility matrix with
  evidence checks, redacted `xdna diagnostics` support bundle.
- Supply chain: clean-install wheel matrix, container startup smoke test,
  scheduled `pip-audit`/Trivy scanning, Dependabot updates, post-release
  verification script and `SECURITY.md` / `CONTRIBUTING.md`.

## [0.1.0] - 2026-12-26

First public release (tag `v0.1.0`, PyPI, GitHub Release and GHCR images).

- Dependency-free diagnostics CLI (`xdna-npu`) with guided `setup`, `doctor`,
  `probe`, `enable` and the recorded capability matrix.
- Unified `xdna` CLI, `xdna-embed` embedding engine, OpenAI-compatible server
  (`/v1/embeddings`, `/v1/rerank`, `/v1/models`, `/health`, `/readyz`,
  `/metrics`) and XDNA 1 NPU kernels.
- Pinned NPU-stack/serving container images, systemd/compose deployment presets,
  OpenAPI schema, Prometheus/Grafana examples, PyPI-first `install.sh`, `.deb`
  and AUR packaging, tag-driven release workflow with SLSA provenance, SBOM,
  `SHA256SUMS` and GHCR digest references.
