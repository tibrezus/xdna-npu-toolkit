# Qwen3-4B-class GEMM stacks on XDNA 1: the measured feasibility record

Issue #229. Measurement-first verdict on the question "can a Qwen3-Embedding-4B-class
(or any multi-GB-weight) GEMM stack do useful embedding forwards on XDNA 1?" — measured,
not projected, per the house rule. Gen-1 only; no XDNA2 assumption anywhere.

Provenance: ONE container session, `xdna-npu-stack:local` built from this tree
(containers/npu-stack/Dockerfile `runtime` target, XRT 2.21.75-2 pair, Phoenix NPU1/AIE2,
firmware 1.5.5.391), toolchain mlir-aie 1.3.2 + llvm-aie 22.0.0.2026120901+13962795
(the recorded pair), `whole_array` emitter at `M=4096`, bf16→bf16, kernel wall times are
medians of 7 in-session repetitions (min within 2% of median everywhere — see the JSON
in the session artifacts; distributions, never cross-run comparisons).

## 1. What was measured

A representative 4B-class layer (BERT-style projections at Qwen3-4B widths: hidden 2560,
FFN 10240, 36 layers ≈ 5.7 GB bf16 layer weights — a slightly light stand-in for the true
GQA stack, 209 MB/layer, and labelled as such). Three of the four layer GEMMs compiled and
ran at M=4096:

| shape | weights | median wall | eff. weight bw | implied TFLOP/s |
|---|---|---|---|---|
| qkvfused 2560→7680 | 39.3 MB | 140.97 ms | 0.28 GB/s | 1.14 |
| o 2560→2560 | 13.1 MB | 50.37 ms | 0.26 GB/s | 0.53 |
| ffn2 10240→2560 | 52.4 MB | 178.25 ms | 0.29 GB/s | 1.20 |

## 2. Finding one: the emitter ceiling bites BEFORE the DMA bound

`ffn1 2560→10240` does not compile: N=10240 / (TILE_N×N_AIE_COLS = 128) = **80 column
tiles**, above the ceiling the `aiecc` resource allocator enforces (~64) — the same gate
`serve/qwen_backend.py` documents for the 0.6B family's gate_up (#28). A 4B FFN width
needs an N-partitioned emitter (two half-N invocations with a concatenated output, or a
double-buffered column split) before ANY 4B-class stack can run all four layer GEMMs.

## 3. Finding two: the bound is COMPUTE, not DMA

The issue drafted the bound as weight streaming: ~8 GB at the measured DMA band
(3.76–10.13 GB/s, Sec. 13) → 0.8–2.1 s/pass floor. The measurement says the kernel
throughput binds first and harder:

- effective weight bandwidth **during** the GEMMs is 0.26–0.29 GB/s — 13–39× BELOW the
  raw DMA band; the funnel is not streaming-starved, it is compute-occupied;
- implied kernel throughput 0.53–1.20 TFLOP/s per shape (o_proj is the laggard);
- 3-shape layer sum **369.6 ms**; ×36 layers = **13.3 s** per 4096-row pass, before ffn1;
- ffn1 at the best measured bandwidth of its siblings: ≥ 178 ms/layer → ≥ 6.4 s;
- **full-pass bound ≥ 19.7 s for 4096 rows ≈ 208 rows/s** — and that assumes ffn1
  compiles and runs at sibling-like throughput.

For an EMBEDDING workload (one forward per text, batched) 208 rows/s is not nothing —
it is a batch-backfill rate, not an interactive rate, and it assumes the shape that
cannot compile.

## 4. The overlap question (drafted as "double-buffered prefetch vs sequential")

Not testable today: overlap requires kernels that process tile N while the next tile K
streams, which the current whole_array design does not express (one xclbin per (K, N),
fully synchronous `run`). Recorded as OPEN, with the arithmetic unchanged: even a
perfect overlap cannot beat the compute bound measured above, because the compute bound
is the binding one (Sec. 3).

## 5. Verdict

**NO-GO** for a 4B-class embedder family on this emitter/kernel generation. Two
unblocking items, in order: (1) N-partitioned whole_array emission for N > ~8192, then
(2) the kernel-throughput work the 0.6B family already needs (#28's rebuild + A/B gate —
the same artifacts measured here are the ones carrying the 3.1e-2 GEMM error recorded in
the #28 comment). Until both land, the 4B-class question stays closed with this record,
and `engine/compile.py`'s tile ceiling remains the machine-enforced first gate.
