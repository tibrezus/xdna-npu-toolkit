#!/usr/bin/env bash
# Run the repo INSIDE the container-local NPU stack (containers/npu-stack).
#
# This is the sanctioned way to do device-bound work on a host whose installed
# XRT pair is ABI-mismatched (#46) -- it needs no sudo and writes nothing to
# the host's /usr. The kernel module and the device node stay host-side.
#
#   ./containers/npu-stack/run.sh                 # doctor inside the stack
#   ./containers/npu-stack/run.sh python -m engine bench -m minilm -b npu
#   ./containers/npu-stack/run.sh python -m pytest -q tests
#
# Host requirements: docker (the `docker` group is enough -- no privileged run,
# /dev/accel/accel0 is world-writable) and unlimited memlock, which XRT needs
# to mmap DMA buffers.
set -euo pipefail

IMAGE=${IMAGE:-xdna-npu-stack:local}
REPO=${REPO:-"$(cd "$(dirname "$0")/../.." && pwd)"}
# Weights, kernels and HF downloads live in the named cache volume under the
# XDG default ($XDG_CACHE_HOME/xdna-npu), so no host source tree is required.
# A legacy XDNA=/path/to/NPU mount is still honoured when explicitly set.
CACHE_VOL=${CACHE_VOL:-xdna-npu-cache}
# The venv is reused across runs so pytest/dev extras are paid once per host.
VENV_VOL=${VENV_VOL:-xdna-npu-venv}

if [[ ! -e /dev/accel/accel0 ]]; then
  echo "no /dev/accel/accel0 on the host -- the NPU is not present/enabled;" >&2
  echo "the container cannot create it (the module is host-side). See scripts/enable-npu.sh." >&2
  exit 1
fi

# $@ is the command to run; with no args, check the stack.
if [[ $# -eq 0 ]]; then set -- python -m xdna_npu doctor; fi

# Quote each argument so `run.sh python -m engine bench -b npu` survives the
# shell inside the container intact (a bare `$*` would word-split quoted args).
cmd=$(printf '%q ' "$@")

# Deps only, never the package itself: /repo is mounted read-only, so a
# `pip install /repo` wheel build fails on write. Tests and the engine import
# from /repo through PYTHONPATH, so only third-party deps are needed. The
# venv lives on a host-cached volume, so that cost is paid once per host,
# not per invocation.

legacy_mounts=()
if [[ -n "${XDNA:-}" ]]; then
  legacy_mounts=(-v "$XDNA:/xdna:ro" -e XDNA_HOME=/xdna)
fi

exec docker run --rm -i \
  --device /dev/accel/accel0 \
  --ulimit memlock=-1:-1 \
  -v "$REPO:/repo:ro" \
  -v "$CACHE_VOL:/cache" \
  -v "$VENV_VOL:/venv" \
  -e XDG_CACHE_HOME=/cache \
  -e HF_HOME=/cache/huggingface \
  -e PYTHONPATH=/repo \
  -w /repo \
  "${legacy_mounts[@]}" \
  "$IMAGE" \
  sh -c "test -x /venv/bin/pip || python3 -m venv /venv; . /venv/bin/activate; pip install -q --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple numpy torch transformers safetensors tokenizers ml_dtypes pytest >/dev/null; exec ${cmd}"
