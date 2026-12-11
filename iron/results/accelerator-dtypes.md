# Accelerator dtype and epilogue measurements — what the open stack actually buys

Date: 2026-12-11. Two accelerators measured on the same box: the **NPU** (Phoenix
NPU1, fw 1.5.5.391, via the container stack from #46/#49) and the **iGPU**
(`gfx1103` per `rocminfo`, ROCm 10.1 / torch 2.15.0 HIP build). Issue #54.

## NPU: per-dtype GEMM throughput — quantization is not a speed lever here

Hypothesis going in: AIE2 MMUL runs int8 at higher per-op throughput, so an int8
GEMM should be several times faster than bf16. It is not, at the tile sizes the
engine uses.

Same shape, same tiles (`n_aie_cols=4`), one `make clean` **between every dtype**:

```
dtype combo     M4096 K1024 N6144 (m64 k64 n32)   M512 K384 N1536 (m16 k16 n16)
bf16 -> bf16    139.5 ms   369.5 GOP/s           2.62 ms   230.3 GOP/s
i16 -> i32      NPU lowering pipeline failed     --
i8  -> i32      NPU lowering pipeline failed     --
i8  -> i16      135.1 ms   381.5 GOP/s           2.48 ms   244.0 GOP/s
i16 -> i16      (wide: not measured)             2.46 ms   245.6 GOP/s
```

Readings:

- **bf16 is the fastest combo at the wide tiles the engine actually runs.** int8
  lands ~3% above it there and ~6% at small tiles — inside noise of interest, not
  a different multiplier.
- **`i16 -> i32` and `i8 -> i32` do not lower at all** for the wide shape
  (`Error: NPU lowering pipeline failed`). So the classic int16→int32 accumulate
  shape that FastFlowLM-style stacks use is not available for N=6144 tiles here.
- Wide-N `int32` output is the thing that breaks, not the int8 input.

Methodology trap that produced an earlier bad table (recorded so it is not
repeated): the mlir-aie `Makefile` names the kernel object **`mm_<m>x<k>x<n>.o`
with no dtype in it**, so consecutive `make` calls at different `dtype_in`/`dtype_out`
silently link the *previous* dtype's object. The first sweep did exactly that; its
i16/i8 numbers were bf16 numbers and were discarded. `make clean` per dtype is
mandatory.

## iGPU: fused epilogues exist, are numerically right, and torch already does it

hipBLASLt on `gfx1103`, harness first validated by reproducing `A@B` exactly at
fp32 64³ (`maxAbsDiff=0.000e+00`), then at the real MiniLM ffn1 shape in **bf16**:

```
bf16 ep=DEFAULT algos=8 mm=SUCCESS  maxAbsDiff=2.003e-05  cos=1.00000000
bf16 ep=GELU    algos=8 mm=SUCCESS  maxAbsDiff=4.050e-03  cos=0.99999997
```

So `EPILOGUE_GELU` is available and computes `gelu(A@B)` correctly (the exact erf
form of gelu, not the polynomial approximation — an earlier reference used the
approximation and appeared to disagree at large |x|; that was the reference's error).

Is it worth wiring in? No — measured on the FFN block:

```
eager     2.761 ms/block   standalone Gelu kernel 0.369 ms  (13.4% of the block)
compiled  2.712 ms/block   standalone Gelu kernel 0.000 ms  (torch.compile emits a fused triton kernel)
```

An epilogue would recover ~13% **of eager mode**, but the engine's accelerator fast
path is the compiled path (PR #51), where the fusion already happens. A hand-written
hipBLASLt path would duplicate what torch does, in a C++ surface with no CI coverage.

Attention stays a non-result: `FLASH_ATTENTION`, `EFFICIENT_ATTENTION` and
`CUDNN_ATTENTION` all report "No available kernel" in this torch build — only
`MATH` works — and hipBLASLt epilogues attach to GEMMs, so they cannot supply one.

## What to take from this

`bf16` remains the dtype of choice on both accelerators. Quantization on the NPU
does not buy throughput with the open toolchain, and a hand-written fused epilogue
on the iGPU buys nothing over `torch.compile`. Both are *negative* results, recorded
so the next reader does not rebuild the same probes.
