# serve/ — servable MiniLM-L6-v2 embeddings (historical: the NPU win here did not hold)

> **Superseded (see #24).** The "beats CPU at batch≥32" claims in this directory
> compared the NPU against **torch CPU fp32**. At the same precision
> (**bf16 vs bf16**) CPU wins: MiniLM 1.23 ms/txt CPU vs 3.34 NPU (**CPU 2.72×
> faster**); Qwen3-0.6B 49.1 vs 92.3 (**CPU 1.88× faster**). Numbers and method
> live in the wiki: https://github.com/tibrezus/xdna-npu-toolkit/wiki/Benchmarks

This pipeline still works and is the reference for correctness (NPU GEMMs
bit-identical to CPU, cos 0.9994 vs fp32). For speed on this machine use
`engine/` (`xdna-embed`), whose `auto` backend measures the backends and picks
the winner instead of assuming it.

The auto-routing here routes small batches to CPU and large ones to the NPU;
with the fair comparison, CPU is the winner at every batch measured so far.

## Quick start

```bash
# auto-routing (default): small batch -> CPU, large batch -> NPU (1.43x at 64)
python -m serve.embed --backend auto --bench 64

# embed some texts
python -m serve.embed "a man eating food" "a man having a meal"

# force a backend
python -m serve.embed --backend torch ...   # CPU (fastest for single queries)
python -m serve.embed --backend npu   ...   # NPU (research / batched)
```

As a library:
```python
from serve.embed import Embedder
e = Embedder(backend="auto")
vecs = e.embed(large_corpus)   # auto-routes to NPU; 1.2-1.37x over CPU
```

## The result (see BENCHMARK.md — v1, int16, CPU baseline was fp32)

| batch | torch-CPU (fp32) | NPU (int16) | speedup |
|---|---|---|---|
| 8 | 11.3 ms/txt | 17.1 | 0.66× (→CPU) |
| 32 | 10.0 | 8.3 | 1.20× |
| 64 | 8.7 | 6.4 | 1.37× |
| 128 | 9.0 | 6.6 | 1.37× |

These CPU figures are fp32. Against torch CPU **bf16** the same NPU path loses
(3.34 vs 1.23 ms/txt at batch 64), which is why the direction is `engine` + CPU
(or the iGPU, tracked by #25), not the NPU, for throughput on XDNA 1.

## How it got here (4 optimizations)
1. **BO pooling** — pre-allocate device buffers once, reuse (2×/GEMM)
2. **torch glue** — gelu/layernorm/softmax/attention on torch C kernels (scipy erf was 170× slower)
3. **QKV fusion** — one 384→1152 GEMM instead of 3 (36→24 dispatches)
4. **Batch scaling** — compile at M=512…8192, route by batch; amortize dispatch overhead

## Files
- `embed.py` — `Embedder` + CLI, auto-routing
- `forward_fast.py` / `forward_fused.py` — optimized forwards (torch glue + QKV fusion)
- `fast_kernel.py` — `FastNpuKernel` (pooled-BO NPU runner)
- `pooled_backend.py` — `MultiMBackend` (shape + M routing)
- `minilm_forward.py` — original pure-numpy reference (int16, NPU/CPU-identical)
- `BENCHMARK.md` — full benchmark + methodology
- `verify_semantics.py` — correctness (correlation 0.99, discrimination PASS)
