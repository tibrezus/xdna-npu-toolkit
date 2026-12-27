# Container-local NPU user-space stack (Closes #46) and published runtime/serve
# images (#208).
#
# WHY a container works for a hardware problem: the amdxdna kernel module and
# /dev/accel/accel0 stay on the HOST (the node is world-writable, major/minor
# 261,0 -- so no privileged container is needed). Only the *user-space* triple
# XRT core + amdxdna plugin + pyxrt has to be internally consistent, and that
# triple is exactly what this image owns. Nothing on the host is touched.
#
# The host breakage this fixes: pacman installs `xrt` 2.25.0 and
# `xrt-plugin-amdxdna` 2.21.75 from the same repo, but the plugin carries the
# same `.2` ABI filename tag while being built against an older core, so XRT
# dlopen-fails it and no device can be opened (`doctor` reports the FAIL and the
# two versions).
#
# Arch keeps every build it ever published on archive.archlinux.org, so a
# matched point-in-time set can be pinned. The set below is chosen by BUILDINFO
# evidence, not by version proximity:
#   xrt                 1:2.21.75-2   builddate 1772200973, links boost 1.89.0
#   xrt-plugin-amdxdna  1:2.21.75-2   builddate 1772201627 -- 654 s later, same
#                                     build session, so built against THIS core
#   boost-libs          1.89.0        the snapshot those binaries link
# `xrt-1:2.21.75-9` is the same version but a NEWER build (boost 1.91.0) and
# then fails to load -- version matching is not enough, the build vintage is
# what matters.
#
# Targets:
#   runtime -> ghcr.io/<owner>/xdna-npu-stack:VERSION  (xdna-npu + xdna-embed)
#   serve   -> ghcr.io/<owner>/xdna-embed:VERSION      (same + HTTP healthcheck)
# Both carry the repository's package and `[serve]` deps; the cache volume is
# mounted at /cache and populated with `xdna-embed prepare <model>`.

FROM archlinux:latest AS base

ARG XRT_VER='1%3A2.21.75-2'
ARG PLUG_VER='1%3A2.21.75-2'
ARG BOOST_VER='boost-libs-1.89.0-1'

RUN set -eux; \
  pacman -Sy --noconfirm; \
  pacman -S --noconfirm --needed \
      python3 python-pip zstd curl ca-certificates \
      protobuf abseil-cpp libdrm jq libgcc gcc-libs; \
  mkdir -p /stack; cd /stack; \
  for spec in "x/xrt/xrt-${XRT_VER}" \
              "x/xrt-plugin-amdxdna/xrt-plugin-amdxdna-${PLUG_VER}" \
              "b/boost-libs/${BOOST_VER}"; do \
    f=$(basename "$spec"); \
    curl -fsSL "https://archive.archlinux.org/packages/${spec}-x86_64.pkg.tar.zst" -o "$f.zst"; \
    tar -C / -xf "$f.zst"; \
  done; \
  rm -rf /stack

# pyxrt lands in the Arch system site-packages, which engine/backends.py appends
# AFTER importing torch (deliberately -- see the comment there: that dir also
# holds Arch's slow torch build, so it must never shadow the venv's).
ENV PATH=/usr/bin:/bin \
    XDNA_SYSTEM_SITE=/usr/lib/python3.14/site-packages

FROM base AS runtime

ENV PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin \
    XDNA_SYSTEM_SITE=/usr/lib/python3.14/site-packages \
    HOME=/cache \
    XDG_CACHE_HOME=/cache \
    XDG_DATA_HOME=/cache \
    HF_HOME=/cache/huggingface \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY xdna_npu ./xdna_npu
COPY engine ./engine
COPY serve ./serve

RUN set -eux; \
  python3 -m venv /opt/venv; \
  /opt/venv/bin/python -m pip install --no-cache-dir --upgrade pip; \
  /opt/venv/bin/python -m pip install --no-cache-dir \
      --index-url https://download.pytorch.org/whl/cpu \
      --extra-index-url https://pypi.org/simple \
      '.[serve]'; \
  rm -rf /src; \
  mkdir -p /cache/xdna-npu /cache/huggingface; \
  chown -R 65534:65534 /cache

COPY containers/npu-stack/entrypoint.sh /usr/local/bin/xdna-entrypoint
RUN chmod 0755 /usr/local/bin/xdna-entrypoint

USER 65534:65534
VOLUME ["/cache"]
ENTRYPOINT ["/usr/local/bin/xdna-entrypoint"]
CMD ["xdna-npu", "--help"]

# The serving variant is the same runtime plus the container contract; model
# weights/kernels live in the /cache volume, prepared with `xdna-embed prepare`.
FROM runtime AS serve

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:8080/health?deep=1" >/dev/null || exit 1
CMD ["xdna-embed", "server", "-m", "minilm", "-b", "npu", "--host", "0.0.0.0", "--port", "8080"]
