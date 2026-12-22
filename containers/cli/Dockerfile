# End-user CLI image for xdna-npu-toolkit (#177).
# Diagnostics are zero-dependency: `docker run --rm <image> probe` works on a
# CPU-only host (the NPU device is optional; mount it for live rows:
#   docker run --rm --device /dev/accel/accel0 xdna-npu-cli probe
# ). For the embedding CLI build with:
#   docker build --build-arg EXTRAS='[serve]' -t xdna-embed-cli containers/cli
FROM python:3.12-slim AS base

ARG EXTRAS=
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY xdna_npu ./xdna_npu
COPY engine ./engine
COPY serve ./serve
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".${EXTRAS}" \
    && xdna-npu --help > /dev/null \
    && rm -rf /src
USER 65534:65534
ENTRYPOINT ["xdna-npu"]
