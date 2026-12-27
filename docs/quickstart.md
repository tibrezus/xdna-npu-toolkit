# Quick starts

Three copy-paste paths. Pick one; deeper details are linked inline.

## 1. Diagnostics (no engine extra)

```bash
pipx install xdna-npu-toolkit
xdna setup
xdna doctor --json
xdna diagnostics --output diagnostics.json
```

`xdna setup` detects the NPU and plans/fixes memlock and power mode, asking
before any root action (`--dry-run`, `--yes`, `--json`). `xdna doctor` prints
the hardware, stack checks and feasibility verdict; `xdna diagnostics` writes
a redacted support bundle for bug reports. See [install.md](install.md),
[cli.md](cli.md), [troubleshooting.md](troubleshooting.md).

## 2. Embeddings

```bash
pipx install 'xdna-npu-toolkit[serve]'
xdna models
xdna prepare minilm
xdna embed -m minilm -b npu "a dog runs in the park"
xdna model-doctor
```

`xdna models` shows weights/kernel readiness and the next command;
`xdna prepare minilm` downloads and SHA-256-verifies the published kernels and
weights into the XDG cache (`$XDG_CACHE_HOME/xdna-npu`). Recommended alias per
family: `bert384 -> minilm`, `qwen -> qwen3-0.6b`. On XDNA 1 the NPU path is
numerically equivalent (cos ≥ 0.999) but slower than CPU/iGPU for small
models; use `-b npu` for offload/power, `-b cpu` or `-b gpu` for speed. See
[engine/README.md](../engine/README.md) and [cli.md](cli.md).

## 3. Serving

Container (published pinned image; prepare the cache once):

```bash
docker volume create xdna-npu-cache
docker run --rm -v xdna-npu-cache:/cache \
  ghcr.io/tibrezus/xdna-embed:0.1.0 xdna-embed prepare minilm
docker run --rm -p 127.0.0.1:8080:8080 \
  --device /dev/accel/accel0 --ulimit memlock=-1:-1 \
  -v xdna-npu-cache:/cache \
  ghcr.io/tibrezus/xdna-embed:0.1.0
curl -fsS 'http://127.0.0.1:8080/health?deep=1'
```

Local install instead of Docker:

```bash
xdna serve -m minilm -b npu --host 127.0.0.1 --port 8080
```

Systemd units, compose profiles (`embed`/`diagnostics`/`cpu`/`gpu`), reverse
proxy TLS/auth, readiness (`/readyz`) and monitoring are in
[deployment.md](deployment.md); the HTTP contract is
[api-reference.md](api-reference.md) / [openapi.yaml](openapi.yaml).
