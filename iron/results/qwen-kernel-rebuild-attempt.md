# Qwen GEMM rebuild attempt — single_core exhausted; whole_array recovers the build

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

## SUPERSEDED: the design space was NOT exhausted (`n_aie_cols` was the key)

The sweep below is kept as the record of what was tried, but its conclusion is
**wrong** and was disproved by recovering the invocation from a surviving
`whole_array/build/` directory whose artifacts are byte-identical (sha256) to the
published `down.{xclbin,insts.txt}` — now scripted at `iron/designs/build_qwen_gemms.sh`
(#28). Two errors in the section below:

1. Every attempt used the **`single_core`** design, whose `Makefile` has **no
   `n_aie_cols` variable at all** — it never passes `--n-aie-cols`, so it runs on a
   single AIE column. The `whole_array` design defaults `n_aie_cols?=4`.
2. The gate was identified correctly (column tiles, not `m`) but the divisor was
   missing: the constraint is `N/n/n_aie_cols <= 64`, **not** `N/n <= 64`. Wide
   `gate_up` (N=6144, n=32) is 192 tiles on one column and 48 across four — which
   lowers and runs.

## Rebuild attempts (single_core only — all failed)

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

**Both claims in that paragraph are false**, kept for the record: `whole_array` at its
default 4 AIE columns builds all four Qwen shapes at these very `m/k/n` values. The
`aie.tile` memory errors came from forcing wide tiling onto a single column.

## What this means (updated after the recovery)

The invocation is recovered and scripted: design `whole_array`, `use_iron=1`,
`n_aie_cols=4`, `m/k/n` = **128x64x32** for `qkv`/`o` and **64x64x32** for
`gate_up`/`down`. `down` reproduces byte-for-byte; the other three build and pass
correctness but differ by sha256 because the published set was compiled with an older
`llvm-aie` nightly (xclbin payloads embed toolchain build ids), so only the one shape
with a surviving build can be identity-checked.

The insts arithmetic was right and is what pointed at the `m` split: `insts =
16 + 322*tiles` with tiles = M/m, so 10320 B (`qkv`/`o`) means `m=128` and 20624 B
(`gate_up`/`down`) means `m=64`. Now **confirmed by rebuild**, not inferred from two
data points.

## End-to-end Qwen run — first time this path was exercised (was previously unmeasured)

Weights resolved from the HF cache (1,191,586,416 bytes, sha256
`0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd`), config matching
the fused plan exactly (28 layers, hidden 1024, q 16 heads x 128 + kv 8 x 128 =
4096, gate 3072 + up 3072 = 6144, down 3072 -> 1024). Earlier notes here said
"Qwen weights absent, path not exercised" — that was true of the weights *dir*, not
of the cache, and the path now runs.

Throughput (batch 64, bf16): cpu 45.8 ms/text, gpu 24.2, npu 969 ms/text at 8 texts
(cold, includes first-call kernel context setup; not a steady-state number).

**`Qwen3 cos 0.80` is accumulation, now measured rather than assumed.** Same 8
texts, NPU kernels vs an fp32 matmul reference through identical numpy/torch glue,
batch padded to the compiled M=4096, residual hidden state compared at increasing
depth:

```
 layers kept   mean cos(h_npu, h_fp32ref)
     1         0.99378
     2         0.98944
     4         0.97844
     8         0.96035
    14         0.92430
    28         0.79616   (min over texts 0.73164)
```

Smooth monotone decay, no cliff at any layer: bf16 error compounding through 28
residual additions. Retrieval quality survives it — cross-backend top-1 is **8/8 in
both directions**, and the NPU's cross-text similarity (mean 0.42, max 0.61) stays
clearly below self-similarity (1.0). The drift moves the scale, not the ordering.

**Rebuilt kernels are interchangeable with the published set** (issue #28 caveat,
withdrawn). Interleaved head-to-head, one kernel per round, same device state,
best-of-6, same M=4096:

```
kernel                  best ms    GOP/s
published               94.7       362.6
rebuilt m=128 (recipe)  93.5       367.4     <- within noise
rebuilt m=64             98.9       347.3
```

and swapping ONLY the rebuilt `qkv` into the 28-layer forward (published `o`/
`gate_up`/`down`, via `XDNA_QWEN_ROOT`) produced **bit-identical** embeddings to the
published-qkv run -- twice: the two mix runs clocked 9515 ms and 7776 ms for the
*same* configuration, a 22% spread that is pure session drift. The earlier
"rebuilt qkv is 3.5x slower" (106.5 vs 46.1 ms) was
**cross-run comparison error**: NPU wall time drifts tens of percent between sessions,
which is also why the two identical mix runs above came in at 9515 ms and 7776 ms.
Rule for this file and every measurement in it: never compare NPU timings across
runs; interleave, or don't compare.
