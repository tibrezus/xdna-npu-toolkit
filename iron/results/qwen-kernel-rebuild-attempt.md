# Qwen GEMM rebuild attempt — the design space is exhausted under this toolchain

Date: 2026-12-11. Phoenix NPU1 (fw 1.5.5.391), Arch host, `mlir_aie==1.3.2` +
`llvm-aie` nightly, run inside `containers/npu-stack/` so the host's ABI-mismatched
XRT pair is irrelevant (see #46/#49).

## Question

Issue #28 asks for Qwen3-Embedding-0.6B kernels. They are **published** and
**verified correct**, but nobody — not a maintainer, not the reporter — can regenerate
them: no build script, log, `.mlir` or `.prj` survives for the artifacts in
`iron/gemms/qwen-gemms-bf16/`. This record is the search for the design that produced
them, and its outcome.

## The published kernels are correct (measured)

Ran all four through the repo's own `serve/fast_kernel.py` on the real device,
against an fp32 CPU reference (M=4096, random normal inputs):

```
 kernel      M      K      N   cos     rel      ms
      qkv   4096   1024   4096  0.999572   0.0365    51.8
        o   4096   2048   1024  0.998382   0.0611    15.4
  gate_up   4096   1024   6144  0.999572   0.0374   168.8
     down   4096   3072   1024  0.996448   0.0825    22.9
```

Layout probe (B = identity → output must equal A's first N columns): **max error
0.0000** on all four, so no transpose/stride bug.

Normalising per-element error by K puts every Qwen kernel in the same band as MiniLM's
healthy kernels — so the `Qwen3 cos 0.80` in the kernels README is **28-layer end-to-end
accumulation, not a defective GEMM**:

```
 kernel      K      N   relMean   relMean/K
ffn1     384   1536   0.03902   1.016e-04
ffn2    1536    384   0.17193   1.119e-04
qkv     1024   4096   0.11247   1.098e-04   (qwen)
o       2048   1024   0.23300   1.138e-04   (qwen)
gate_up 1024   6144   0.11201   1.094e-04   (qwen)
down    3072   1024   0.35086   1.142e-04   (qwen)
```

A lower *runtime* M against a kernel compiled for a larger M is not wrong at the GEMM
level: identical quality at M=512 / 1024 / 4096 (`cos` 0.998384 / 0.998384 / 0.998385).
The dangerous direction is a kernel compiled for a **smaller** M than the data supplied
(rows silently skipped), which is what `serve/qwen_backend.py`'s `assert M == self.M`
prevents.

## Rebuild attempts (all failed)

`programming_examples/basic/matrix_multiplication/single_core`, both `use_placed=1` and
`use_iron=1`, at the M/K/N the kernels README documents:

```
M4096 K1024 N6144 m64  k64 n32  -> aie.dma_bd  Size 3 exceeds [1:64]
M4096 K1024 N6144 m128 k64 n32 -> aie.dma_bd  Size 3 exceeds [1:64]
M4096 K1024 N6144 m32  k32 n96 -> aie.dma_bd  Size 1 exceeds [0:1023]
M4096 K1024 N6144 m128 k64 n96 -> aie.tile    allocated buffers exceeded available memory
M4096 K2048 N1024 m128 k64 n32 -> aie.dma_bd  Size 1 exceeds [0:1023]
```

The first gate fires on `<size = 192, stride = 0>` on the A buffer. **192 = N/n**
(6144/32), i.e. the number of *column* tiles — not `m`, and not the M tiling.
So the kernels README's "gate_up/down use m=64 (m=128 fails NPU lowering on wide N)"
does not describe this toolchain: at the parameters above, **both** m values fail
identically, and the deciding parameter is `n`, with the constraint `N/n <= 64`.

Raising `n` to clear that gate then fails a second, independent gate. Sweeping `n` and
shrinking `M`:

```
n=96, M in {4096,2048,1024,512}   -> aie.tile allocated buffers exceeded available memory
n=64, M=512                     -> aie.dma_bd  Size 3 exceeds [1:64]   (N/n = 96)
```

So for gate_up (K=1024, N=6144) under this toolchain there is **no local-memory
parameter set that satisfies both lowering gates**, at any M tested. `whole_array` and
`cascade` designs fail the same way (`aie.tile`, and `cascade` has no runnable target
in this checkout); bank-aware allocation (`use_linear_buf_alloc=0`) does not help.

## What this means

The published artifacts remain the supported way to use the Qwen path. To rebuild them,
the missing input is the original **design + `m/k/n` + `llvm-aie` vintage** — supply that
(or the `.mlir` they were compiled from) and this becomes a scripted build.

Insts sizes hint at the original tile counts: `insts = 16 + 322*tiles` with
tiles = M/m, so qkv/o at 10320 B and gate_up/down at 20624 B implies gate_up used **twice
as many M tiles** as qkv — consistent with m=64 vs m=128 — but that is an inference from
two data points, not a recovered invocation.
