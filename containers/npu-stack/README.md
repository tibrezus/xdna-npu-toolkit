# Official container images (#208)

The tag-driven release workflow publishes two matched NPU runtime images to
GHCR. Both embed the pinned XRT core + amdxdna plugin + pyxrt stack, the
`xdna_npu` diagnostics package, and the frozen `engine`/`serve` runtime.

| Image | Purpose |
|---|---|
| `ghcr.io/tibrezus/xdna-npu-stack:<version>` | `xdna-npu` diagnostics + `xdna-embed` CLI |
| `ghcr.io/tibrezus/xdna-embed:<version>` | the same runtime with `EXPOSE 8080` and a `/health?deep=1` `HEALTHCHECK` |

Use the immutable version tag (or the `@sha256:<digest>` reference printed in
the release job summary / `image-digest-<image>` artifact) in deployments.
Never use a floating tag as the production default.

## Diagnostics

```bash
docker run --rm \
  --device /dev/accel/accel0 \
  --ulimit memlock=-1:-1 \
  ghcr.io/tibrezus/xdna-npu-stack:0.1.0 xdna-npu doctor
```

`xdna-npu probe` works without the device mount on a CPU-only host; mount
`/dev/accel/accel0` for live AIE/firmware rows. The image runs as UID 65534
(non-root) and needs only the device node and unlimited memlock — the
`amdxdna` kernel module and device node stay host-side and are never created
inside the container. The node is normally world-writable (`/dev/accel/accel0`);
if your udev rules restrict it, grant the container user access on the host
instead of running the container privileged.

## Prepare the model cache once

```bash
docker volume create xdna-npu-cache
docker run --rm -v xdna-npu-cache:/cache \
  ghcr.io/tibrezus/xdna-embed:0.1.0 xdna-embed prepare minilm
```

`prepare` is idempotent: it downloads the model weights and the pinned kernel
family into `$XDG_CACHE_HOME/xdna-npu` (`/cache/xdna-npu` in the image) and
verifies their SHA-256 digests. No host source tree or `$HOME/source/NPU` mount
is required.

## Serving

```bash
docker run --rm -p 127.0.0.1:8080:8080 \
  --device /dev/accel/accel0 \
  --ulimit memlock=-1:-1 \
  -v xdna-npu-cache:/cache \
  ghcr.io/tibrezus/xdna-embed:0.1.0

curl -fsS 'http://127.0.0.1:8080/health?deep=1'
```

The image's default command runs `xdna-embed server -m minilm -b npu --host
0.0.0.0 --port 8080`, and its `HEALTHCHECK` probes `/health?deep=1`. Compose
deployment is in [`containers/serve/docker-compose.yml`](../serve/docker-compose.yml):

```bash
docker compose -f containers/serve/docker-compose.yml --profile embed up -d
curl -fsS 'http://127.0.0.1:8080/health?deep=1'
```

## Local build (contributors / offline)

The published images are built from the same multi-target Dockerfile:

```bash
docker build -f containers/npu-stack/Dockerfile --target runtime \
  -t xdna-npu-stack:local .
docker build -f containers/npu-stack/Dockerfile --target serve \
  -t xdna-embed:local .
XDNA_EMBED_IMAGE=xdna-embed:local \
  docker compose -f containers/serve/docker-compose.yml --profile embed up -d
```

For repo tests inside the matched stack, `containers/npu-stack/run.sh` can
still mount a checkout read-only (`./containers/npu-stack/run.sh ...`); it uses
the `xdna-npu-cache` named volume for weights/kernels.
