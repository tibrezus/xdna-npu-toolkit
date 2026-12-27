#!/bin/sh
# Entrypoint for the published NPU-stack and serving images (#208).
#
# Exposes both console scripts without requiring the caller to know a shell:
#   docker run ... IMAGE xdna-npu doctor
#   docker run ... IMAGE xdna-embed server -m minilm -b npu
#   docker run ... IMAGE python -m xdna_npu doctor
# A bare command is treated as `xdna-npu <args>` (preserving the historical
# `xdna-npu-cli` probe behaviour), and no arguments prints `xdna-npu --help`.
set -eu

case "${1:-}" in
  "")
    set -- xdna-npu --help
    ;;
  xdna-npu|xdna-embed|python|python3|bash|sh|/bin/sh|/bin/bash)
    ;;
  *)
    set -- xdna-npu "$@"
    ;;
esac

exec "$@"
