# Serving benchmark — v2 (SUPERSEDED: unfair CPU baseline; see #24)

> **Read this first.** The `torch-CPU` column below is **fp32**. bf16 GEMM is
> roughly half the work of fp32, so "NPU beats CPU 2.2–3.2×" measured the NPU
> against a slower-than-it-should-have-been opponent. The same-precision
> (bf16 vs bf16) re-measurement reverses it:
>
> | model | torch CPU bf16 | bf16 NPU | verdict |
> |---|---|---|---|
> | MiniLM-L6-v2 (batch 64) | **1.23** ms/txt | 3.34 | CPU **2.72×** faster |
> | Qwen3-Embedding-0.6B (batch 64) | **49.1** ms/txt | 92.3 | CPU **1.88×** faster |
>
> Full method and reasoning: wiki
> https://github.com/tibrezus/xdna-npu-toolkit/wiki/Benchmarks
>
> What still stands from this page: the NPU-path improvements themselves —
> 922 GOPS bf16 GEMMs, no quant/dequant tax, cos(npu, fp32-ref) 0.9994, and
> the QKV fusion. (The "4-context driver limit" listed here has since been
> measured as false — see the correction below.) Only the *comparison* was wrong.

## Definitive result (MiniLM-L6-v2, seq=64, 7840HS, bf16 NPU vs **fp32** CPU)

## Definitive result (MiniLM-L6-v2, seq=64, 7840HS, bf16 NPU)

| batch | M | torch-CPU | bf16 NPU | speedup | (v1 int16 was) |
|------:|--:|----------:|---------:|--------:|------:|
| 8 | 512 | 9.70 ms/txt | 9.78 | 0.99× | 0.84× |
| 16 | 1024 | 8.92 | 6.22 | **1.43×** | 1.00× |
| 32 | 2048 | 8.95 | 4.07 | **2.20×** | 1.20× |
| 64 | 4096 | 8.70 | 3.34 | **2.60×** | 1.37× |
| 128 | 8192 | 8.76 | 2.72 | **3.22×** | 1.37× |

**Auto-routing embedder** (`backend="auto"`): 8 texts → CPU; 64 texts → bf16 NPU → **2.80× faster**; 128 texts → 2.77×.

## What changed v1→v2 (Phase 1 = bf16, issue #17)

The int16 path quantized activations to int16 around each GEMM (36×/forward),
ran the GEMM, then dequantized back to float. bf16 removes ALL of that:

1. **Faster GEMM**: NPU1 bf16 MMUL (4,8,4)=128 MAC/cycle vs i16 (4,4,4)=64.
   Measured bf16 GEMM = **922 GOPS** vs i16 771 (1.20×). NPU1 bf16 is native.
2. **No quant/dequant**: the per-Linear quantize→GEMM→dequantize round-trip is
   gone. Activations stay bf16 end to end. This is the bigger win — it removes
   host-side per-op overhead AND the int32-accumulator dequant math.
3. **Better accuracy**: bf16 path cos(npu, fp32-ref) = **0.9994** vs int16's ~0.78.
   bf16 is more accurate than int16 quantization. No quality regression.
4. **torch bf16 glue**: layernorm/softmax/gelu/attention run as torch bf16 ops
   (torch upcasts internally for accuracy). torch↔numpy bf16 conversion is a
   zero-copy int16-bit-view round-trip (verified bit-identical).

## The QKV fusion (kept from v1)
Q/K/V weights concatenated → one 384→1152 GEMM (24→ dispatches, shared input).
Bit-identical to separate. This is orthogonal to dtype; works in bf16.

## ~~Critical constraint discovered: 4-context limit~~ — WRONG, corrected

This section claimed the `amdxdna` driver allows only **4 simultaneous
`hw_context`**s. **It does not.** Measured on this box: 24 distinct xclbins and
96 `hw_context` objects register and hold simultaneously (`pyxrt.device
.register_xclbin` + `hw_context`, no failure at either count). See
`iron/results/npu-capability-coverage.md`.

What is actually true, and measured: amdxdna **serialises kernel execution**.
The four Qwen GEMMs enqueued together and then waited take 102.6 ms; the same
four run one at a time take 103.8 ms — no overlap, so extra contexts buy
concurrency but not parallel speed.

Consequences, restated honestly:

- The serving embedder still uses **ONE compiled M (4096, batch 64)**, but that
  is a design choice about padding cost and memory, not a driver limit. Small
  batches go to CPU because the per-dispatch overhead is not paid off at low M.
- **Resident-weight optimization (O5) is NOT blocked by context count** — per-layer
  weight baking would need ~24 contexts and 24 is demonstrably available. Whether
  it is worth doing is a separate question, and the measured answer is still "
  no": the weight copy is ~0.03 ms, negligible against the GEMM time. The conclusion
  stands; the reason given for it was false.
- **Fusion (O3/O4/O9) is a perf win, not a necessity.** It no longer frees a
  context budget, because there is no budget to free. The case for fusion is
  dispatch/round-trip overhead and intermediate traffic — which is what the
  `+ffn1` measurement in `iron/results/fusion-experiment.md` actually tests.

## Why the NPU wins at batch ≥ 16 **(against an fp32 CPU baseline — superseded)**
Per-dispatch fixed overhead ~0.5ms. At batch 64 (M=4096) the bf16 GEMMs hit 922
GOPS with no quant tax, so the 24 dispatches' overhead is dwarfed by compute.
The crossover dropped to batch ~8 (was ~24 with int16). The win grows with batch.

## Correctness (bf16)
- per-text cos(npu, fp32-torch): **0.9992–0.9995** (mean 0.9994)
- semantics: paraphrase 0.77 > unrelated 0.03 — strong discrimination, PASS
- bf16 GEMM single-kernel rel-err 0.017 (within bf16's ~3-digit precision)

## Files
- `embed.py` — `Embedder(backend="auto"|"npu"|"torch")`, auto-routes, single-M NPU
- `forward_bf16.py` — bf16 forward (NPU GEMMs + torch glue + QKV fusion)
- `bf16_backend.py` — `Bf16Backend` (pooled bf16 kernels, routes by shape)
- `fast_kernel.py` — `FastNpuKernel` (dtype-generic, pooled BOs, async-ready)
- `verify_bf16.py` — correctness (cos 0.9994, PASS)
- `bench_bf16.py` — the benchmark behind this table

## Open (Phase 1+) — note: #19/#20/#21/#22 are closed; see their results
- **O6 tiling sweep (#18)**: push 922→~1300 GOPS per GEMM (currently ~45% of peak)
- **O5 resident weight BOs (#19)** — closed: pooled BOs + pipelined `run_many()`
  gave 2.1× / 4.0× on dispatch (iron/results/npu-dispatch-optimization.md)
- **O3/O4/O9 fusion (#20/#21/#22)** — closed: the requant+layout wall means
  on-device fusion does not pay off at this scale (iron/results/fusion-experiment.md)
