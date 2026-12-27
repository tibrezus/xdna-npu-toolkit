# Background: why can't I run LLMs on my XDNA 1 NPU?

The XDNA NPU is a **spatial dataflow accelerator**, not a programmable GPU. It cannot
run arbitrary code — every op must be *offline compiled, place-and-routed onto the AIE
tile array*, and shipped as an `.xclbin` overlay bitstream. Running a transformer
therefore needs four proprietary layers stacked on top of the open kernel driver:

1. an **operator compiler** (VAIP / Vitis AI),
2. **precompiled overlays** (`.xclbin` binaries),
3. an **ONNX-RT execution provider**, and
4. a **tuned, quantized model zoo**.

That entire stack is built Windows-first, and the open turnkey Linux runners
(FastFlowLM, Lemonade 10) compile their overlays for **XDNA 2** (Strix Point:
8 columns, AIE2P tiles, ~50 TOPS). Your XDNA 1 chip is 5 columns of AIE-ML (~10 TOPS);
an 8-column AIE2P overlay simply cannot load on it. There is no open AIE overlay
compiler and no redistributable Phoenix overlay, so it cannot be rebuilt from source.

This is **not** fixable by removing the `cols < 8` guard in those tools — that just
changes the error from a clean message to an XRT overlay-load failure. See the
[full feasibility analysis](https://github.com/tibrezus/FastFlowLM/blob/docs/xdna1-feasibility/docs/XDNA1-FEASIBILITY.md)
in the FastFlowLM fork.

## The realistic local-LLM path on a 7840HS

Use the **integrated GPU (Radeon 780M) via ROCm/HIP**, which shares system memory:

```bash
# llama.cpp with: -DLLAMA_HIPBLAS=ON -DLLAMA_HIP_UMA=ON
```

Set **no** `HSA_OVERRIDE_GFX_VERSION` / `PYTORCH_ROCM_ARCH` if `rocminfo` already
lists your tile (on this machine it lists `gfx1103`). Those exports are for
fooling a stack into building for a tile it does not know — aimed at the wrong
tile (e.g. `gfx1100` on a `gfx1103` box) they break the build instead.

The NPU stays enabled and ready for classic ONNX vision/NLP workloads once a
redistributable Phoenix overlay exists.

## Measurement history

All measured kernel, capability and attention records live under `iron/results/`
and are summarized in [`capability-matrix.md`](capability-matrix.md) and
[`kernel-library.md`](kernel-library.md); the benchmark table for the embedding
engine is in [`engine/README.md`](../engine/README.md) and the
[Benchmarks wiki page](https://github.com/tibrezus/xdna-npu-toolkit/wiki/Benchmarks).
Those files are frozen measurement records (ADR-0001): corrections are appended,
not rewritten.
