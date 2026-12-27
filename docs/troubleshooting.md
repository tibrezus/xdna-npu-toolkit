# Troubleshooting

Start with the redacted support bundle:

```bash
xdna diagnostics --output diagnostics.json
```

Attach `diagnostics.json` to a bug report (template:
`.github/ISSUE_TEMPLATE/bug_report.md`). It redacts your home directory,
username, hostname and credential-shaped values before writing.

## `xdna doctor` reports an XRT / plugin mismatch

`xrt` and `xrt-plugin-amdxdna` are separate packages; after an `xrt` upgrade
the plugin may carry the same `.2` ABI tag while being built against a
different core, so dlopen fails and no device opens. Run the device-bound work
in the matched container instead of touching the host:

```bash
./containers/npu-stack/run.sh
docker run --rm --device /dev/accel/accel0 --ulimit memlock=-1:-1 \
  ghcr.io/tibrezus/xdna-npu-stack:0.1.0 xdna-npu doctor
```

`xdna setup` routes this blocker to `./containers/npu-stack/run.sh`.

## Memlock or power-mode checks fail

```bash
sudo xdna enable        # installs memlock drop-in + sets power performance
# log out and back in for the memlock drop-in to apply, then:
xdna doctor
```

Or let `xdna setup` plan and apply the fixes with confirmation (`--dry-run`
shows the plan, `--yes` skips the prompt). Host power-mode changes may need
root; inside a container they can fail with `EACCES` — that is expected and
does not affect inference.

## NPU model says missing weights or kernels

```bash
xdna models
xdna prepare minilm
xdna model-doctor
xdna selftest -m minilm
```

`xdna prepare` is idempotent and verifies SHA-256 digests. By default the cache
is `$XDG_CACHE_HOME/xdna-npu` (`~/.cache/xdna-npu`); legacy `XDNA_HOME` /
`XDNA_GEMM_ROOT` overrides still work. `xdna model-doctor` exits 0 when
healthy, 1 on device-stack failures and 2 on missing model artifacts.

## Kernel-target mismatch (XDNA 2 / aie2p)

Shipped families target `aie2` (XDNA 1). On an XDNA 2 device `xdna info` flags
the mismatch and refuses to load an `aie2` family before any device call;
compile with `xdna compile <model> --target aie2p` (device-free verified, not
yet device-verified on this repo). See [`compatibility.md`](compatibility.md).

## Server does not become healthy

- Liveness is `GET /health`; deep readiness is `GET /health?deep=1` or
  `GET /readyz` (`503` carries the reason).
- Check the cache volume has the model: `xdna models` / prepare the mount.
- Inside Docker the container runs as UID 65534; the cache volume must be
  writable and `/dev/accel/accel0` must be accessible on the host.
- `--models` warmup failures stop the server at startup instead of serving 503s.
- Logs are structured: `--log-level debug --log-format json`.

## Why can't I run LLMs on XDNA 1?

That is a hardware/toolchain limitation, not a misconfiguration: read
[background.md](background.md) for the full feasibility analysis and the
integrated-GPU fallback. For embeddings/CNN workloads that do work on XDNA 1,
start from [quickstart.md](quickstart.md).

## Getting help

Include `xdna --version`, the output of `xdna diagnostics --output
diagnostics.json`, and your exact command line in
[an issue](https://github.com/tibrezus/xdna-npu-toolkit/issues/new/choose).
