"""xdna-npu-toolkit inference engine — llama.cpp-style embedding serving.

Subcommands (see `xdna-embed --help`):
    embed     one-shot / batch embeddings (like `llama-embedding`)
    server    OpenAI-compatible /v1/embeddings HTTP server (like `llama-server --embedding`)
    bench     benchmark backends (npu / cpu / auto)
    list      show models compiled/supported on this NPU
    info      show backend availability + NPU device status

Backends:
    npu   AMD XDNA1 NPU via IRON bf16 GEMMs (requires pre-compiled kernels)
    cpu   torch CPU bf16 (works for ANY HuggingFace model)
    gpu   accelerator (Radeon iGPU via torch's ROCm/HIP build; ANY HF model)
    auto  measure every candidate this machine can run, keep the winners

The NPU path requires GEMM xclbins compiled for a model's specific Linear shapes
(unlike llama.cpp's universal GGUF loader). See `xdna-embed list` for what is
compiled, and `xdna-embed info` for device/backend status.
"""

# The version's single home is xdna_npu/__init__.py (#94); re-exported here so
# `xdna-embed --version` cannot drift from `xdna-npu --version`. Intentional
# cross-package coupling: both packages ship in the one xdna-npu-toolkit wheel.
from xdna_npu import __version__ as __version__
