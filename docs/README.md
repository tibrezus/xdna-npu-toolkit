# Documentation map

Task-oriented pages:

- [install.md](install.md) — PyPI/pipx, `install.sh`, package managers, containers
- [quickstart.md](quickstart.md) — diagnostics, embeddings, serving in one command block each
- [deployment.md](deployment.md) — systemd, compose profiles, reverse proxy TLS/auth, monitoring
- [troubleshooting.md](troubleshooting.md) — common blockers and the support bundle
- [api-reference.md](api-reference.md) — HTTP endpoints and [openapi.yaml](openapi.yaml)

Reference and generated pages:

- [cli.md](cli.md) — unified `xdna` CLI, global flags, config precedence, exit codes, completions/man
- [compatibility.md](compatibility.md) — distro/kernel/XRT/plugin/Python/mlir-aie/firmware/XDNA matrix (generated, evidence-checked)
- [capability-matrix.md](capability-matrix.md) — recorded XDNA 1 capability facts (generated)
- [kernel-library.md](kernel-library.md) / [kernel-manifest.json](kernel-manifest.json) — measured kernels + pinned artifacts (generated)
- [man/](man/) — generated man pages (`xdna.1`, `xdna-npu.1`, `xdna-embed.1`)
- [background.md](background.md) — LLM feasibility analysis and measurement-history pointers
- [adr/](adr/README.md) — architecture decision records

Project governance lives at the repository root: [CHANGELOG.md](../CHANGELOG.md),
[SECURITY.md](../SECURITY.md), [CONTRIBUTING.md](../CONTRIBUTING.md) and
[RELEASING.md](../RELEASING.md).

Generated pages are produced by scripts under `scripts/` and drift-checked by
`tests/`; edit the source (`xdna_npu/*.py`) and regenerate.
